"""Tests for P4.4 — Terminal outcome classification, cleanup, A1 signal & AST isolation (XIV-83)."""

from __future__ import annotations

import ast
import threading
from pathlib import Path

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.pipelines import (
    ColumnGroupSpec,
    EstimatorSpec,
    PipelineSpecification,
    PipelineTaskType,
    PreprocessingSpec,
    StepSpec,
)
from agentic_automl.sandbox import (
    CleanupStatus,
    EffectiveResourceLimits,
    ExecutionOutcomeStatus,
    RawContainerRun,
    SandboxExecutionPolicy,
    SandboxExecutionRequest,
    SandboxManager,
    SandboxSettings,
    TrainingContextReference,
    map_outcome_to_a1_signal,
)
from agentic_automl.sandbox.worker_entry import main as worker_main


class _StubSandboxAdapter:
    def __init__(self, outcome_kind: str) -> None:
        self.outcome_kind = outcome_kind

    def check_image_available(self, image: str) -> tuple[bool, str | None]:
        return True, None

    def cleanup_container(self, container_name: str) -> tuple[bool, str | None]:
        return (self.outcome_kind != "cleanup_fail"), (
            "docker rm -f failed" if self.outcome_kind == "cleanup_fail" else None
        )

    def run_container(
        self,
        *,
        container_name: str,
        request: SandboxExecutionRequest,
        input_host_dir: Path,
        output_host_dir: Path,
        dataset_host_file: Path | None,
        cancel_event: threading.Event | None,
    ) -> RawContainerRun:
        eff = EffectiveResourceLimits(
            cpu_limit=request.policy.limits.cpu_limit,
            memory_mb=request.policy.limits.memory_mb,
            disk_mb=request.policy.limits.disk_mb,
            pids_limit=request.policy.limits.pids_limit,
            timeout_seconds=request.policy.limits.timeout_seconds,
            network_disabled=True,
            user=request.policy.non_root_user,
            read_only_root_fs=True,
            capabilities_dropped=True,
            no_new_privileges=True,
            verified_by_runtime=True,
        )
        if self.outcome_kind == "success":
            rc = worker_main(
                [
                    "--spec",
                    str(input_host_dir / "spec.json"),
                    "--profile",
                    str(input_host_dir / "profile.json"),
                    "--task",
                    str(input_host_dir / "task.json"),
                    "--output",
                    str(output_host_dir / "worker_result.json"),
                ]
            )
            return RawContainerRun(
                exit_code=rc,
                stdout="ok",
                stderr="",
                duration_seconds=0.1,
                effective_limits=eff,
            )
        if self.outcome_kind == "timeout":
            return RawContainerRun(
                exit_code=137, stdout="", stderr="timeout", duration_seconds=1.0, timed_out=True
            )
        if self.outcome_kind == "oom":
            return RawContainerRun(
                exit_code=137, stdout="", stderr="oom", duration_seconds=0.5, oom_killed=True
            )
        if self.outcome_kind == "cancelled":
            return RawContainerRun(
                exit_code=143, stdout="", stderr="sigterm", duration_seconds=0.2, cancelled=True
            )
        if self.outcome_kind == "infra_fail":
            return RawContainerRun(
                exit_code=None,
                stdout="",
                stderr="",
                duration_seconds=0.1,
                infrastructure_error="Docker daemon socket reset",
            )
        if self.outcome_kind == "cleanup_fail":
            return RawContainerRun(
                exit_code=0,
                stdout="",
                stderr="",
                duration_seconds=0.1,
                cleanup_ok=False,
                cleanup_error="Container removal failed",
            )
        return RawContainerRun(
            exit_code=2,
            stdout="",
            stderr="Candidate error",
            duration_seconds=0.1,
        )


@pytest.mark.unit
def test_outcome_classification_cleanup_and_a1_signal_mapping(
    isolated_workspace: ManagedWorkspace,
    synthetic_classification_csv: Path,
) -> None:
    manager = DatasetManager(isolated_workspace)
    ver = manager.ingest_local_path(synthetic_classification_csv).version_record
    assert ver is not None
    profile = DatasetProfiler().profile_dataset(
        manager, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="churn"
    )
    req = build_normalized_request(
        request_id="req_p4_4",
        version_record=ver,
        objective_original="Predict binary churn classification",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, profile)
    spec = PipelineSpecification(
        candidate_id="cand_p4_4",
        dataset_reference=ver.to_f3_reference(),
        target_column="churn",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        columns=ColumnGroupSpec(
            numerical_columns=("tenure_months", "monthly_spend"),
            categorical_columns=("plan_tier", "region"),
        ),
        preprocessing=PreprocessingSpec(
            enabled=True,
            numerical_steps=(StepSpec(component_id="num_imputer_mean"),),
            categorical_steps=(StepSpec(component_id="encoder_onehot"),),
        ),
        estimator=EstimatorSpec(component_id="clf_random_forest"),
    )
    settings = SandboxSettings()
    exec_req = SandboxExecutionRequest(
        run_id="run_p4_4",
        candidate_id="cand_p4_4",
        correlation_id="corr_p4_4",
        spec=spec,
        dataset_profile=profile,
        task_assessment=task,
        dataset_relative_path=ver.storage_locator,
        training_context=TrainingContextReference(
            target_column="churn",
            task_type=PipelineTaskType.BINARY_CLASSIFICATION,
            evaluation_metric="f1",
        ),
        policy=SandboxExecutionPolicy(image=settings.approved_image),
    )

    expected = [
        ("success", ExecutionOutcomeStatus.SUCCEEDED, "completed", True),
        ("candidate_fail", ExecutionOutcomeStatus.CANDIDATE_FAILED, "candidate_failed", True),
        ("timeout", ExecutionOutcomeStatus.TIMED_OUT, "timed_out", True),
        ("oom", ExecutionOutcomeStatus.RESOURCE_LIMIT_TERMINATED, "resource_exhausted", True),
        ("cancelled", ExecutionOutcomeStatus.CANCELLED, "cancelled", True),
        (
            "infra_fail",
            ExecutionOutcomeStatus.INFRASTRUCTURE_FAILED,
            "retryable_infra_failure",
            True,
        ),
        ("cleanup_fail", ExecutionOutcomeStatus.CLEANUP_FAILED, "cleanup_alert", False),
    ]
    for kind, exp_status, exp_disp, exp_lease_ready in expected:
        sbx = SandboxManager(isolated_workspace, settings, adapter=_StubSandboxAdapter(kind))
        res = sbx.execute(exec_req)
        assert res.status == exp_status
        assert res.lease_release_ready is exp_lease_ready
        if kind == "cleanup_fail":
            assert res.cleanup_status == CleanupStatus.FAILED
        else:
            assert res.cleanup_status == CleanupStatus.SUCCEEDED
        sig = map_outcome_to_a1_signal(res)
        assert sig["a1_suggested_disposition"] == exp_disp

    # Cancellation before launch.
    cancel_ev = threading.Event()
    cancel_ev.set()
    sbx_pre = SandboxManager(isolated_workspace, settings, adapter=_StubSandboxAdapter("success"))
    pre_res = sbx_pre.execute(exec_req, cancel_event=cancel_ev)
    assert pre_res.status == ExecutionOutcomeStatus.CANCELLED


@pytest.mark.unit
def test_sandbox_package_ast_boundary_isolation() -> None:
    pkg_dir = Path(__file__).resolve().parents[2] / "src" / "agentic_automl" / "sandbox"
    forbidden = {"llm", "optuna", "streamlit", "sqlite3"}
    for py_file in sorted(pkg_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden
                    assert not alias.name.startswith("agentic_automl.llm")
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden
                assert not node.module.startswith("agentic_automl.llm")
