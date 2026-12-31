"""Section 04 E2E integration tests: D1-D4 -> A1/A3/A2/A4 -> P1-P4 -> M1-M5."""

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
from agentic_automl.contracts import verify_snapshot_lineage
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    RunLivenessState,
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
    OllamaProvider,
    ReadinessReport,
    ResponseFormatMode,
    RuntimeStatus,
)
from agentic_automl.llm.provider import ProviderCallOutput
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
            duration_seconds=0.03,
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


class _MockAgentLLM(LLMProvider):
    """Mock F2 provider returning single-family batch first, then diverse top-up."""

    def __init__(self) -> None:
        super().__init__(LLMSettings())
        self.calls = 0
        self.prompts: list[str] = []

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
        self.prompts.append("\n".join(m.content for m in request.messages))
        if self.calls == 1:
            payload = {
                "strategies": [
                    {
                        "model_family": "linear",
                        "estimator_id": "clf_logistic_regression",
                        "estimator_params": {"max_iter": 1000},
                        "numerical_step_ids": ["num_imputer_median", "scaler_standard"],
                        "categorical_step_ids": ["cat_imputer_most_frequent", "encoder_onehot"],
                        "feature_selector_id": None,
                        "tuning_intensity": "light",
                        "suggested_max_trials": 2,
                        "primary_metric": "f1",
                        "metric_rationale": "F1 fits binary churn",
                        "rationale": "Linear baseline",
                        "assumptions": ["Tabular features"],
                    }
                ]
            }
        else:
            payload = {
                "strategies": [
                    {
                        "model_family": "bagging_ensemble",
                        "estimator_id": "clf_random_forest",
                        "estimator_params": {"n_estimators": 30},
                        "numerical_step_ids": ["num_imputer_median"],
                        "categorical_step_ids": ["cat_imputer_most_frequent", "encoder_onehot"],
                        "feature_selector_id": None,
                        "tuning_intensity": "light",
                        "suggested_max_trials": 2,
                        "primary_metric": "f1",
                        "metric_rationale": "F1 fits binary churn",
                        "rationale": "Non-linear ensemble top-up",
                        "assumptions": ["Tabular features"],
                    }
                ]
            }
        return ProviderCallOutput(
            text_content=json.dumps(payload),
            done=True,
            done_reason="stop",
            model_name=self._settings.model_name,
            model_digest="sha256:mock",
            runtime_version="0.40",
            prompt_tokens=150,
            completion_tokens=90,
            response_mode_used=response_mode,
        )


def _write_larger_clf_csv(path: Path, n: int = 80) -> Path:
    rng = np.random.default_rng(7)
    tiers = ("basic", "plus", "pro")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tenure", "spend", "tier", "email", "churn"])
        for i in range(n):
            tenure = int(rng.integers(1, 48))
            spend = float(round(20.0 + rng.uniform(0.0, 90.0), 2))
            tier = tiers[i % len(tiers)]
            email = f"fake.user{i:03d}@example.test"
            churn = 1 if (spend > 60.0 and tenure < 24) or i % 5 == 0 else 0
            w.writerow([tenure, spend, tier, email, churn])
    return path


@pytest.mark.integration
def test_section04_end_to_end_agentic_workflow_with_option_a_topup_hpo_and_report(
    isolated_workspace, tmp_path: Path
) -> None:
    csv_path = _write_larger_clf_csv(tmp_path / "churn_pii.csv")
    dm = DatasetManager(isolated_workspace)
    intake = dm.ingest_local_path(csv_path)
    ver = intake.version_record
    assert ver is not None
    profile = DatasetProfiler().profile_dataset(
        dm,
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        target_column="churn",
    )
    user_req = build_normalized_request(
        request_id="req_sec04_001",
        version_record=ver,
        objective_original="Predict customer churn maximizing f1",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(user_req, profile)
    priv_ctrl = PrivacyController(isolated_workspace, dm)
    priv_assessment = priv_ctrl.assess_and_sanitize(
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        profile=profile,
    )

    sbx = SandboxManager(
        isolated_workspace,
        settings=SandboxSettings(),
        adapter=_InProcessOptionAAdapter(),
    )
    tc = TrainingController(sbx)
    hpo = OptimizationController(tc)
    mock_llm = _MockAgentLLM()

    orch = AutoMLOrchestrator(
        workspace=isolated_workspace,
        settings=AgentSettings(a1_max_candidates=3, a1_max_total_experiments=12),
        llm_provider=mock_llm,
        privacy_controller=priv_ctrl,
        training_controller=tc,
        optimization_controller=hpo,
    )

    run_record = orch.run_workflow(
        run_id="run_sec04_001",
        correlation_id="corr_sec04_001",
        user_request=user_req,
        dataset_profile=profile,
        task_assessment=task,
        privacy_assessment=priv_assessment,
        dataset_relative_path=ver.storage_locator,
        dataset_manager=dm,
        split_config=SplitConfig(n_splits=3),
        enable_hpo=True,
        run_final_test=True,
        generate_report=True,
    )

    assert run_record.state == RunState.COMPLETED, (
        f"warnings={run_record.warnings}, error={run_record.error}"
    )
    assert run_record.budget_consumption.top_ups_used == 1
    assert mock_llm.calls == 2
    assert all("fake.user000@example.test" not in p for p in mock_llm.prompts)
    assert all("email" not in p.lower() for p in mock_llm.prompts)

    assert len(run_record.candidates) == 2
    assert all(c.state == CandidateState.SUCCEEDED for c in run_record.candidates)
    assert run_record.selection_record is not None
    assert run_record.selection_record.outcome_status in {
        SelectionOutcomeStatus.SELECTED,
        SelectionOutcomeStatus.SELECTED_WITH_TIE_BREAKER,
    }
    assert run_record.selection_record.final_test_completed is True
    assert run_record.report is not None
    assert run_record.report.report.report_status == ReportStatus.COMPLETE

    # Verify F3 snapshot lineage and D1 lease release + A1 liveness.
    verify_snapshot_lineage(orch.state_service.get_snapshot_lineage("run_sec04_001"))
    assert orch.state_service.get_run_liveness("run_sec04_001") == RunLivenessState.COMPLETED
    leases = dm.list_active_leases(ver.dataset_id, version_id=ver.version_id)
    assert leases == ()


@pytest.mark.integration
def test_section04_cooperative_cancellation_releases_lease_and_marks_cancelled(
    isolated_workspace, synthetic_classification_csv
) -> None:
    dm = DatasetManager(isolated_workspace)
    intake = dm.ingest_local_path(synthetic_classification_csv)
    ver = intake.version_record
    assert ver is not None
    profile = DatasetProfiler().profile_dataset(
        dm,
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        target_column="churn",
    )
    user_req = build_normalized_request(
        request_id="req_sec04_can",
        version_record=ver,
        objective_original="Predict churn",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(user_req, profile)
    priv_ctrl = PrivacyController(isolated_workspace, dm)
    priv = priv_ctrl.assess_and_sanitize(
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        profile=profile,
    )
    sbx = SandboxManager(
        isolated_workspace,
        settings=SandboxSettings(),
        adapter=_InProcessOptionAAdapter(),
    )
    orch = AutoMLOrchestrator(
        workspace=isolated_workspace,
        training_controller=TrainingController(sbx),
    )
    orch.request_cancellation("run_sec04_can", reason="Pre-dispatched cancel signal")
    rec = orch.run_workflow(
        run_id="run_sec04_can",
        correlation_id="corr_sec04_can",
        user_request=user_req,
        dataset_profile=profile,
        task_assessment=task,
        privacy_assessment=priv,
        dataset_relative_path=ver.storage_locator,
        dataset_manager=dm,
        budget_policy=RunBudgetPolicy(budget_id="bud_can", run_timeout_seconds=60.0),
    )
    assert rec.state == RunState.CANCELLED
    leases = dm.list_active_leases(ver.dataset_id, version_id=ver.version_id)
    assert leases == ()


@pytest.mark.ollama
@pytest.mark.integration
def test_section04_live_ollama_agentic_workflow(
    isolated_workspace, tmp_path: Path
) -> None:
    """Opt-in live Ollama E2E verification (--run-ollama)."""
    csv_path = _write_larger_clf_csv(tmp_path / "live_churn.csv", n=60)
    dm = DatasetManager(isolated_workspace)
    intake = dm.ingest_local_path(csv_path)
    ver = intake.version_record
    assert ver is not None
    profile = DatasetProfiler().profile_dataset(
        dm,
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        target_column="churn",
    )
    user_req = build_normalized_request(
        request_id="req_sec04_live",
        version_record=ver,
        objective_original="Predict churn maximizing f1",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(user_req, profile)
    priv_ctrl = PrivacyController(isolated_workspace, dm)
    priv = priv_ctrl.assess_and_sanitize(
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        profile=profile,
    )
    provider = OllamaProvider(LLMSettings())
    readiness = provider.check_readiness(force_refresh=True)
    if not readiness.is_ready:
        pytest.skip(f"Local Ollama not ready: {readiness.runtime_status.value}")

    sbx = SandboxManager(
        isolated_workspace,
        settings=SandboxSettings(),
        adapter=_InProcessOptionAAdapter(),
    )
    orch = AutoMLOrchestrator(
        workspace=isolated_workspace,
        llm_provider=provider,
        privacy_controller=priv_ctrl,
        training_controller=TrainingController(sbx),
    )
    rec = orch.run_workflow(
        run_id="run_sec04_live",
        correlation_id="corr_sec04_live",
        user_request=user_req,
        dataset_profile=profile,
        task_assessment=task,
        privacy_assessment=priv,
        dataset_relative_path=ver.storage_locator,
        dataset_manager=dm,
        split_config=SplitConfig(n_splits=3),
        enable_hpo=False,
        run_final_test=True,
        generate_report=True,
    )
    assert rec.state in {RunState.COMPLETED, RunState.COMPLETED_WITH_WARNINGS}
    assert rec.selection_record is not None
    assert rec.report is not None
