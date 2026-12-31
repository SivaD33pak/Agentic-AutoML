"""T2.1 — Core Contracts, Orchestration, Isolation & Budget Propagation Tests (XIV-153)."""

from __future__ import annotations

import csv
import json
import threading
from pathlib import Path

import numpy as np
import pytest

from agentic_automl.agents import (
    AgentSettings,
    AutoMLOrchestrator,
    CandidateState,
    RunBudgetPolicy,
    RunState,
)
from agentic_automl.artifacts import ArtifactManager
from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import verify_snapshot_lineage
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.evaluation import SelectionOutcomeStatus
from agentic_automl.hpo import OptimizationController
from agentic_automl.llm import (
    LLMProvider,
    LLMSettings,
    ModelAvailability,
    ReadinessReport,
    ResponseFormatMode,
    RuntimeStatus,
)
from agentic_automl.llm.provider import ProviderCallOutput
from agentic_automl.memory import ExperimentRepository
from agentic_automl.privacy import PrivacyController
from agentic_automl.reporting import ReportStatus
from agentic_automl.sandbox import (
    EffectiveResourceLimits,
    RawContainerRun,
    SandboxManager,
    SandboxSettings,
)
from agentic_automl.sandbox.worker_entry import main as worker_main
from agentic_automl.training import SplitConfig, TrainingController


class _InProcessOptionAAdapter:
    def check_image_available(self, image: str) -> tuple[bool, str | None]:
        return True, None

    def cleanup_container(self, container_name: str) -> tuple[bool, str | None]:
        return True, None

    def run_container(
        self,
        *,
        container_name: str,
        request,
        input_host_dir: Path,
        output_host_dir: Path,
        dataset_host_file: Path | None,
        cancel_event: threading.Event | None,
    ) -> RawContainerRun:
        argv = [
            "--spec",
            str(input_host_dir / "spec.json"),
            "--profile",
            str(input_host_dir / "profile.json"),
            "--task",
            str(input_host_dir / "task.json"),
            "--output",
            str(output_host_dir / "worker_result.json"),
            "--mode",
            request.policy.worker_mode,
        ]
        if request.job_config is not None:
            argv.extend(["--job-config", str(input_host_dir / "job_config.json")])
        if dataset_host_file is not None:
            argv.extend(["--dataset", str(dataset_host_file)])
        rc = worker_main(argv)
        return RawContainerRun(
            exit_code=rc,
            stdout="option_a_ok",
            stderr="",
            duration_seconds=0.02,
            effective_limits=EffectiveResourceLimits(
                cpu_limit=1.0,
                memory_mb=1024,
                disk_mb=256,
                pids_limit=64,
                timeout_seconds=120.0,
                network_disabled=True,
                user="10001:10001",
                read_only_root_fs=True,
                capabilities_dropped=True,
                no_new_privileges=True,
                verified_by_runtime=True,
            ),
        )


class _MixedValidAndInvalidLLM(LLMProvider):
    """Returns 1 valid candidate + 1 invalid unlisted-estimator candidate for isolation test."""

    def __init__(self) -> None:
        super().__init__(LLMSettings())
        self.calls = 0

    def _probe_runtime_and_model(self, timeout_seconds: float) -> ReadinessReport:
        return ReadinessReport(
            provider="ollama",
            endpoint=self._settings.endpoint,
            configured_model=self._settings.model_name,
            runtime_status=RuntimeStatus.AVAILABLE,
            model_availability=ModelAvailability.AVAILABLE,
        )

    def _execute_provider_call(
        self,
        *,
        request,
        effective_generation,
        response_mode: ResponseFormatMode,
        timeout_seconds: float,
    ) -> ProviderCallOutput:
        self.calls += 1
        schema_name = request.response_format.schema_name
        if schema_name == "a2.strategy_batch" and self.calls == 1:
            payload = {
                "strategies": [
                    {
                        "model_family": "unlisted",
                        "estimator_id": "nonexistent_unsafe_estimator",
                        "numerical_step_ids": ["num_imputer_median"],
                        "categorical_step_ids": ["cat_imputer_most_frequent", "encoder_onehot"],
                        "primary_metric": "f1",
                        "rationale": "Invalid candidate that must stop at A2/P1 validation",
                    },
                    {
                        "model_family": "linear",
                        "estimator_id": "clf_logistic_regression",
                        "estimator_params": {"max_iter": 500},
                        "numerical_step_ids": ["num_imputer_median", "scaler_standard"],
                        "categorical_step_ids": ["cat_imputer_most_frequent", "encoder_onehot"],
                        "tuning_intensity": "light",
                        "suggested_max_trials": 2,
                        "primary_metric": "f1",
                        "rationale": "Valid linear baseline",
                    },
                ]
            }
        elif schema_name == "a2.strategy_batch":
            payload = {
                "strategies": [
                    {
                        "model_family": "bagging_ensemble",
                        "estimator_id": "clf_random_forest",
                        "estimator_params": {"n_estimators": 20},
                        "numerical_step_ids": ["num_imputer_median"],
                        "categorical_step_ids": ["cat_imputer_most_frequent", "encoder_onehot"],
                        "tuning_intensity": "light",
                        "suggested_max_trials": 2,
                        "primary_metric": "f1",
                        "rationale": "Valid ensemble top-up",
                    }
                ]
            }
        else:
            payload = {
                "model_family": "bagging_ensemble",
                "estimator_id": "clf_random_forest",
                "estimator_params": {"n_estimators": 20},
                "numerical_step_ids": ["num_imputer_median"],
                "categorical_step_ids": ["cat_imputer_most_frequent", "encoder_onehot"],
                "tuning_intensity": "light",
                "suggested_max_trials": 2,
                "primary_metric": "f1",
                "rationale": "Valid ensemble after repair",
            }
        return ProviderCallOutput(
            text_content=json.dumps(payload),
            done=True,
            done_reason="stop",
            model_name=self._settings.model_name,
            model_digest="sha256:mock",
            runtime_version="0.40",
            prompt_tokens=120,
            completion_tokens=80,
            response_mode_used=response_mode,
        )


def _write_clf_csv(path: Path, n: int = 60) -> Path:
    rng = np.random.default_rng(11)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["f_num1", "f_num2", "f_cat", "target"])
        for i in range(n):
            x1 = float(round(rng.normal(10.0, 3.0), 3))
            x2 = float(round(rng.uniform(0.0, 1.0), 3))
            cat = ("a", "b", "c")[i % 3]
            y = 1 if (x1 > 10.2 and x2 > 0.4) or i % 7 == 0 else 0
            writer.writerow([x1, x2, cat, y])
    return path


@pytest.mark.integration
def test_t2_1_full_contracts_lineage_budget_and_candidate_isolation(
    isolated_workspace: ManagedWorkspace, tmp_path: Path
) -> None:
    csv_path = _write_clf_csv(tmp_path / "t21_clf.csv")
    dm = DatasetManager(isolated_workspace)
    intake = dm.ingest_local_path(csv_path)
    assert intake.version_record is not None
    ver = intake.version_record

    profile = DatasetProfiler().profile_dataset(
        dm, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="target"
    )
    req = build_normalized_request(
        request_id="req_t21_001",
        version_record=ver,
        objective_original="Classify target maximizing f1",
        target_column="target",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, profile)
    priv = PrivacyController(isolated_workspace, dm)
    priv_assessment = priv.assess_and_sanitize(
        dataset_id=ver.dataset_id, version_id=ver.version_id, profile=profile
    )

    sbx = SandboxManager(
        isolated_workspace, settings=SandboxSettings(), adapter=_InProcessOptionAAdapter()
    )
    tc = TrainingController(sbx)
    hpo = OptimizationController(tc)
    repo = ExperimentRepository(isolated_workspace)
    art_mgr = ArtifactManager(isolated_workspace)
    try:
        orch = AutoMLOrchestrator(
            workspace=isolated_workspace,
            settings=AgentSettings(
                a1_max_candidates=3,
                a1_max_total_experiments=10,
                a1_max_concurrent_tasks=2,
            ),
            llm_provider=_MixedValidAndInvalidLLM(),
            privacy_controller=priv,
            training_controller=tc,
            optimization_controller=hpo,
            experiment_repository=repo,
            artifact_manager=art_mgr,
        )
        run_record = orch.run_workflow(
            run_id="run_t21_001",
            correlation_id="corr_t21_001",
            user_request=req,
            dataset_profile=profile,
            task_assessment=task,
            privacy_assessment=priv_assessment,
            dataset_relative_path=ver.storage_locator,
            dataset_manager=dm,
            budget_policy=RunBudgetPolicy(
                budget_id="bud_t21",
                run_timeout_seconds=120.0,
                max_candidates=3,
                max_total_experiments=10,
            ),
            split_config=SplitConfig(n_splits=3),
            enable_hpo=True,
            run_final_test=True,
            generate_report=True,
            package_final_artifact=True,
        )

        assert run_record.state in {RunState.COMPLETED, RunState.COMPLETED_WITH_WARNINGS}
        assert run_record.run_id == "run_t21_001"
        assert run_record.correlation_id == "corr_t21_001"
        assert len(run_record.candidates) >= 1
        assert any(c.state == CandidateState.SUCCEEDED for c in run_record.candidates)
        assert run_record.budget_consumption.experiments_executed <= 10
        assert run_record.selection_record is not None
        assert run_record.selection_record.outcome_status in {
            SelectionOutcomeStatus.SELECTED,
            SelectionOutcomeStatus.SELECTED_WITH_TIE_BREAKER,
        }
        assert run_record.selection_record.final_test_completed is True
        assert run_record.report is not None
        assert run_record.report.report.report_status == ReportStatus.COMPLETE
        assert run_record.diagnostics.get("e1_persisted") is True
        assert run_record.diagnostics.get("packaging_status") == "verified"

        # F3 snapshot lineage & transition sequence integrity
        lineage = orch.state_service.get_snapshot_lineage("run_t21_001")
        verify_snapshot_lineage(lineage)
        assert dm.list_active_leases(ver.dataset_id, version_id=ver.version_id) == ()
    finally:
        repo.close()
