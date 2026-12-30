"""Tests for P4.3 — Docker CLI flags, image fail-closed check, and Option A worker (XIV-82)."""

from __future__ import annotations

import json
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
    DockerCliSandboxAdapter,
    ExecutionOutcomeStatus,
    RawContainerRun,
    SandboxErrorCode,
    SandboxExecutionPolicy,
    SandboxExecutionRequest,
    SandboxManager,
    SandboxSettings,
    TrainingContextReference,
)
from agentic_automl.sandbox.worker_entry import main as worker_main


@pytest.mark.unit
def test_docker_cli_command_flags_and_fail_closed_when_image_unavailable(
    isolated_workspace: ManagedWorkspace,
    synthetic_classification_csv: Path,
    tmp_path: Path,
) -> None:
    manager = DatasetManager(isolated_workspace)
    ver = manager.ingest_local_path(synthetic_classification_csv).version_record
    assert ver is not None
    profile = DatasetProfiler().profile_dataset(
        manager, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="churn"
    )
    req = build_normalized_request(
        request_id="req_p4_3",
        version_record=ver,
        objective_original="Predict binary churn",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, profile)
    spec = PipelineSpecification(
        candidate_id="cand_p4_3",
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
        estimator=EstimatorSpec(component_id="clf_logistic_regression"),
    )
    settings = SandboxSettings()
    exec_req = SandboxExecutionRequest(
        run_id="run_p4_3",
        candidate_id="cand_p4_3",
        correlation_id="corr_p4_3",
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

    # 1. Verify exact Docker CLI security flags.
    cli = DockerCliSandboxAdapter(settings)
    cmd = cli.build_run_command(
        container_name="automl_test_c1",
        request=exec_req,
        input_host_dir=tmp_path / "in",
        output_host_dir=tmp_path / "out",
        dataset_host_file=tmp_path / "data.csv",
    )
    assert "--network=none" in cmd
    assert "--read-only" in cmd
    assert "--cap-drop=ALL" in cmd
    assert "--security-opt=no-new-privileges:true" in cmd
    assert "10001:10001" in cmd
    assert "agentic_automl.sandbox.worker_entry" in cmd

    # 2. Verify fail-closed when image is unavailable (no unsandboxed fallback!).
    class _MissingImageAdapter:
        def check_image_available(self, image: str) -> tuple[bool, str | None]:
            return False, "Image not built locally"

        def run_container(self, **kwargs) -> RawContainerRun:  # pragma: no cover
            raise AssertionError("run_container must not be called when image is missing")

        def cleanup_container(self, container_name: str) -> tuple[bool, str | None]:
            return True, None

    sbx = SandboxManager(isolated_workspace, settings, adapter=_MissingImageAdapter())
    res = sbx.execute(exec_req)
    assert res.status == ExecutionOutcomeStatus.INFRASTRUCTURE_FAILED
    assert res.error is not None
    assert res.error.code == SandboxErrorCode.IMAGE_UNAVAILABLE.value
    assert res.cleanup_status == CleanupStatus.NOT_NEEDED

    # 3. Verify Option A worker_entry executes in-process P3 assembly + P4 validation from JSON.
    in_dir = tmp_path / "w_in"
    out_dir = tmp_path / "w_out"
    in_dir.mkdir()
    out_dir.mkdir()
    (in_dir / "spec.json").write_text(spec.model_dump_json(), encoding="utf-8")
    (in_dir / "profile.json").write_text(profile.model_dump_json(), encoding="utf-8")
    (in_dir / "task.json").write_text(task.model_dump_json(), encoding="utf-8")
    exit_code = worker_main(
        [
            "--spec",
            str(in_dir / "spec.json"),
            "--profile",
            str(in_dir / "profile.json"),
            "--task",
            str(in_dir / "task.json"),
            "--output",
            str(out_dir / "worker_result.json"),
            "--mode",
            "verify_p3_assembly",
        ]
    )
    assert exit_code == 0
    worker_out = json.loads((out_dir / "worker_result.json").read_text(encoding="utf-8"))
    assert worker_out["status"] == "succeeded"
    assert worker_out["artifact_validation_valid"] is True
    assert worker_out["pipeline_steps"] == ["preprocessor", "estimator"]
