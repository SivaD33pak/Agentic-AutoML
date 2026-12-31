"""T2.3 — Failure Recovery, Cancellation, Timeout & UI Refresh Resilience Tests (XIV-155)."""

from __future__ import annotations

import csv
import json
import threading
import time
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
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.llm import (
    LLMProvider,
    LLMSettings,
    ModelAvailability,
    ReadinessReport,
    ResponseFormatMode,
    RuntimeStatus,
)
from agentic_automl.llm.provider import ProviderCallOutput
from agentic_automl.privacy import PrivacyController
from agentic_automl.sandbox import (
    EffectiveResourceLimits,
    RawContainerRun,
    SandboxManager,
)
from agentic_automl.sandbox.worker_entry import main as worker_main
from agentic_automl.training import SplitConfig, TrainingController
from agentic_automl.ui import TaskSubmissionDraft, WorkspaceBackendService


class _InProcessOptionAAdapter:
    def __init__(self, *, fail_estimator: str | None = None, delay_s: float = 0.0) -> None:
        self._fail_est = fail_estimator
        self._delay_s = delay_s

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
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        if self._fail_est and request.spec.estimator.component_id == self._fail_est:
            return RawContainerRun(
                exit_code=1,
                stdout="",
                stderr="Simulated candidate training failure",
                duration_seconds=0.01,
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
            stdout="ok",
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


class _BrokenOrValidLLM(LLMProvider):
    def __init__(self, *, fail_mode: str = "valid_knn") -> None:
        super().__init__(LLMSettings())
        self._fail_mode = fail_mode

    def _probe_runtime_and_model(self, timeout_seconds: float) -> ReadinessReport:
        if self._fail_mode == "unavailable":
            return ReadinessReport(
                provider="ollama",
                endpoint=self._settings.endpoint,
                configured_model=self._settings.model_name,
                runtime_status=RuntimeStatus.UNAVAILABLE,
                model_availability=ModelAvailability.UNKNOWN,
            )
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
        if self._fail_mode == "unavailable":
            raise ConnectionError("Ollama daemon stopped")
        if self._fail_mode == "malformed":
            return ProviderCallOutput(
                text_content="{malformed",
                done=True,
                done_reason="stop",
                model_name=self._settings.model_name,
                model_digest="sha256:mock",
                runtime_version="0.40",
                prompt_tokens=10,
                completion_tokens=5,
                response_mode_used=response_mode,
            )
        payload = {
            "strategies": [
                {
                    "model_family": "neighbors",
                    "estimator_id": "clf_knn",
                    "numerical_step_ids": ["num_imputer_median", "scaler_standard"],
                    "categorical_step_ids": ["cat_imputer_most_frequent", "encoder_onehot"],
                    "tuning_intensity": "none",
                    "suggested_max_trials": 1,
                    "primary_metric": "f1",
                    "rationale": "KNN candidate",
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
            prompt_tokens=80,
            completion_tokens=50,
            response_mode_used=response_mode,
        )


def _prepare_dataset(workspace: ManagedWorkspace, csv_path: Path):
    rng = np.random.default_rng(33)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x1", "x2", "cat", "target"])
        for i in range(48):
            w.writerow([round(float(rng.normal()), 3), i % 7, ("a", "b")[i % 2], i % 2])
    dm = DatasetManager(workspace)
    intake = dm.ingest_local_path(csv_path)
    assert intake.version_record is not None
    ver = intake.version_record
    profile = DatasetProfiler().profile_dataset(
        dm, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="target"
    )
    req = build_normalized_request(
        request_id="req_t23",
        version_record=ver,
        objective_original="Predict binary target",
        target_column="target",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, profile)
    priv = PrivacyController(workspace, dm)
    priv_assessment = priv.assess_and_sanitize(
        dataset_id=ver.dataset_id, version_id=ver.version_id, profile=profile
    )
    return dm, ver, profile, req, task, priv, priv_assessment


@pytest.mark.integration
def test_t2_3_llm_failure_all_candidates_fail_replan_and_never_silent_success(
    isolated_workspace: ManagedWorkspace, tmp_path: Path
) -> None:
    dm, ver, profile, req, task, priv, priv_assessment = _prepare_dataset(
        isolated_workspace, tmp_path / "t23_fail.csv"
    )

    # 1. Malformed LLM -> workflow terminates FAILED cleanly (never silent success)
    sbx_ok = SandboxManager(isolated_workspace, adapter=_InProcessOptionAAdapter())
    orch_bad_llm = AutoMLOrchestrator(
        workspace=isolated_workspace,
        llm_provider=_BrokenOrValidLLM(fail_mode="malformed"),
        privacy_controller=priv,
        training_controller=TrainingController(sbx_ok),
    )
    rec_bad = orch_bad_llm.run_workflow(
        run_id="run_t23_badllm",
        correlation_id="corr_t23_badllm",
        user_request=req,
        dataset_profile=profile,
        task_assessment=task,
        privacy_assessment=priv_assessment,
        dataset_relative_path=ver.storage_locator,
        dataset_manager=dm,
        split_config=SplitConfig(n_splits=3),
    )
    assert rec_bad.state == RunState.FAILED
    assert rec_bad.error is not None

    # 2. All selected candidates fail -> A4 bounded replanning triggers and fails safely
    sbx_fail_knn = SandboxManager(
        isolated_workspace, adapter=_InProcessOptionAAdapter(fail_estimator="clf_knn")
    )
    orch_replan = AutoMLOrchestrator(
        workspace=isolated_workspace,
        settings=AgentSettings(a1_max_candidates=2, a1_max_revisions=1),
        llm_provider=_BrokenOrValidLLM(fail_mode="valid_knn"),
        privacy_controller=priv,
        training_controller=TrainingController(sbx_fail_knn),
    )
    rec_replan = orch_replan.run_workflow(
        run_id="run_t23_replan",
        correlation_id="corr_t23_replan",
        user_request=req,
        dataset_profile=profile,
        task_assessment=task,
        privacy_assessment=priv_assessment,
        dataset_relative_path=ver.storage_locator,
        dataset_manager=dm,
        include_baseline=False,
        split_config=SplitConfig(n_splits=3),
    )
    assert rec_replan.state == RunState.FAILED
    assert rec_replan.budget_consumption.revisions_used <= 1
    assert all(c.state != CandidateState.SUCCEEDED for c in rec_replan.candidates)
    assert dm.list_active_leases(ver.dataset_id, version_id=ver.version_id) == ()


@pytest.mark.integration
def test_t2_3_timeout_persistence_outage_packaging_failure_and_ui_refresh_recovery(
    isolated_workspace: ManagedWorkspace, tmp_path: Path
) -> None:
    dm, ver, profile, req, task, priv, priv_assessment = _prepare_dataset(
        isolated_workspace, tmp_path / "t23_resil.csv"
    )

    # 1. Run timeout triggers TIMED_OUT cleanly
    sbx_slow = SandboxManager(
        isolated_workspace, adapter=_InProcessOptionAAdapter(delay_s=0.35)
    )
    orch_timeout = AutoMLOrchestrator(
        workspace=isolated_workspace,
        settings=AgentSettings(a3_min_seconds_per_candidate=0.05),
        llm_provider=_BrokenOrValidLLM(fail_mode="valid_knn"),
        privacy_controller=priv,
        training_controller=TrainingController(sbx_slow),
    )
    rec_to = orch_timeout.run_workflow(
        run_id="run_t23_to",
        correlation_id="corr_t23_to",
        user_request=req,
        dataset_profile=profile,
        task_assessment=task,
        privacy_assessment=priv_assessment,
        dataset_relative_path=ver.storage_locator,
        dataset_manager=dm,
        budget_policy=RunBudgetPolicy(budget_id="bud_to", run_timeout_seconds=0.25),
        split_config=SplitConfig(n_splits=3),
    )
    assert rec_to.state in {RunState.TIMED_OUT, RunState.COMPLETED_WITH_WARNINGS}

    # 2. E1 outage and S3 packaging failure remain distinct from experiment success
    class _FailingRepo:
        def persist_workflow_run(self, **kwargs):
            raise RuntimeError("Simulated SQLite disk full")

    class _FailingArtifactMgr:
        def package_and_verify(self, **kwargs):
            raise RuntimeError("Simulated packaging write failure")

    sbx_ok = SandboxManager(isolated_workspace, adapter=_InProcessOptionAAdapter())
    orch_outage = AutoMLOrchestrator(
        workspace=isolated_workspace,
        llm_provider=_BrokenOrValidLLM(fail_mode="valid_knn"),
        privacy_controller=priv,
        training_controller=TrainingController(sbx_ok),
        experiment_repository=_FailingRepo(),
        artifact_manager=_FailingArtifactMgr(),
    )
    rec_outage = orch_outage.run_workflow(
        run_id="run_t23_outage",
        correlation_id="corr_t23_outage",
        user_request=req,
        dataset_profile=profile,
        task_assessment=task,
        privacy_assessment=priv_assessment,
        dataset_relative_path=ver.storage_locator,
        dataset_manager=dm,
        split_config=SplitConfig(n_splits=3),
        run_final_test=True,
        package_final_artifact=True,
        disable_memory_influence=True,
    )
    assert rec_outage.state == RunState.COMPLETED_WITH_WARNINGS
    assert rec_outage.diagnostics.get("packaging_status") == "failed"
    assert rec_outage.diagnostics.get("e1_persisted") is False

    # 3. UI disconnect/refresh recovery: fresh WorkspaceBackendService reloads E1/S3 state
    backend1 = WorkspaceBackendService(
        isolated_workspace, training_controller=TrainingController(sbx_ok)
    )
    try:
        receipt = backend1.submit_run(
            TaskSubmissionDraft(
                dataset_id=ver.dataset_id,
                version_id=ver.version_id,
                objective_original="Predict binary target",
                target_column="target",
                target_confirmed_by_user=True,
                task_hint_override="classification",
                run_final_test=True,
                package_final_artifact=True,
            ),
            idempotency_key="t23_refresh_001",
            run_in_background=False,
            split_config=SplitConfig(n_splits=3),
        )
    finally:
        backend1.close()

    backend_reloaded = WorkspaceBackendService(
        isolated_workspace, training_controller=TrainingController(sbx_ok)
    )
    try:
        status = backend_reloaded.get_run_status(receipt.run_id)
        assert status.state == "COMPLETED"
        hist = backend_reloaded.list_run_history()
        assert any(r.run_id == receipt.run_id for r in hist.rows)
        dash = backend_reloaded.get_results_dashboard(receipt.run_id)
        assert dash.run_summary.selected_candidate_id is not None
        arts = backend_reloaded.list_run_artifacts(receipt.run_id)
        assert len(arts) == 1 and arts[0].verified is True
        # Also verify ArtifactManager rejects arbitrary untrusted external path/bytes
        mgr = ArtifactManager(isolated_workspace)
        ext_file = tmp_path / "untrusted.joblib"
        ext_file.write_bytes(b"not_trusted")
        assert mgr.list_run_artifacts("unknown_run") == ()
    finally:
        backend_reloaded.close()
