"""Section 05 end-to-end integration tests: D1->D2->D3->P1->P2->P3->P4 (Option A)."""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import deserialize_contract_json, serialize_contract_json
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
    build_and_assemble_pipeline,
)
from agentic_automl.sandbox import (
    CleanupStatus,
    DockerCliSandboxAdapter,
    EffectiveResourceLimits,
    ExecutionOutcomeStatus,
    RawContainerRun,
    SandboxExecutionPolicy,
    SandboxExecutionRequest,
    SandboxExecutionResult,
    SandboxManager,
    SandboxSettings,
    TrainingContextReference,
    validate_pipeline_artifact,
)
from agentic_automl.sandbox.worker_entry import main as worker_main


class _OptionAInProcessAdapter:
    """Simulates Docker container transport by running Option A worker_entry from JSON inputs."""

    def check_image_available(self, image: str) -> tuple[bool, str | None]:
        return True, None

    def cleanup_container(self, container_name: str) -> tuple[bool, str | None]:
        return True, None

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
                "--mode",
                request.policy.worker_mode,
            ]
        )
        return RawContainerRun(
            exit_code=rc,
            stdout="option_a_worker_ok",
            stderr="",
            duration_seconds=0.05,
            effective_limits=EffectiveResourceLimits(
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
            ),
        )


@pytest.mark.integration
def test_section05_end_to_end_classification_and_regression_option_a(
    isolated_workspace: ManagedWorkspace,
    synthetic_classification_csv: Path,
    synthetic_regression_csv: Path,
) -> None:
    manager = DatasetManager(isolated_workspace)
    settings = SandboxSettings()
    sbx = SandboxManager(isolated_workspace, settings, adapter=_OptionAInProcessAdapter())

    # 1. Classification E2E
    ver_clf = manager.ingest_local_path(synthetic_classification_csv).version_record
    assert ver_clf is not None
    prof_clf = DatasetProfiler().profile_dataset(
        manager, dataset_id=ver_clf.dataset_id, version_id=ver_clf.version_id, target_column="churn"
    )
    req_clf = build_normalized_request(
        request_id="req_sec05_clf",
        version_record=ver_clf,
        objective_original="Predict binary churn classification",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task_clf = TaskAnalyzer().assess(req_clf, prof_clf)
    spec_clf = PipelineSpecification(
        candidate_id="cand_sec05_clf",
        run_id="run_sec05_clf",
        dataset_reference=ver_clf.to_f3_reference(),
        target_column="churn",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        columns=ColumnGroupSpec(
            numerical_columns=("tenure_months", "monthly_spend"),
            categorical_columns=("plan_tier", "region"),
        ),
        preprocessing=PreprocessingSpec(
            enabled=True,
            numerical_steps=(
                StepSpec(component_id="num_imputer_median"),
                StepSpec(component_id="scaler_standard"),
            ),
            categorical_steps=(
                StepSpec(component_id="cat_imputer_most_frequent"),
                StepSpec(component_id="encoder_onehot", params={"sparse_output": False}),
            ),
            feature_selection=StepSpec(component_id="selector_variance_threshold"),
        ),
        estimator=EstimatorSpec(component_id="clf_hist_gradient_boosting", params={"max_iter": 25}),
    )
    assembled_clf = build_and_assemble_pipeline(
        spec_clf, dataset_profile=prof_clf, task_assessment=task_clf
    )
    assert validate_pipeline_artifact(
        assembled_clf, dataset_profile=prof_clf, task_assessment=task_clf
    ).valid

    res_clf = sbx.execute(
        SandboxExecutionRequest(
            run_id="run_sec05_clf",
            candidate_id="cand_sec05_clf",
            correlation_id="corr_sec05_clf",
            spec=spec_clf,
            dataset_profile=prof_clf,
            task_assessment=task_clf,
            dataset_relative_path=ver_clf.storage_locator,
            training_context=TrainingContextReference(
                target_column="churn",
                task_type=PipelineTaskType.BINARY_CLASSIFICATION,
                evaluation_metric="f1",
            ),
            policy=SandboxExecutionPolicy(image=settings.approved_image),
        ),
        assembled_artifact=assembled_clf,
    )
    assert res_clf.status == ExecutionOutcomeStatus.SUCCEEDED
    assert res_clf.cleanup_status == CleanupStatus.SUCCEEDED
    assert res_clf.lease_release_ready is True
    assert res_clf.worker_output["status"] == "succeeded"
    assert res_clf.worker_output["full_config_hash"] == assembled_clf.result.full_config_hash

    roundtrip = deserialize_contract_json(
        SandboxExecutionResult,
        serialize_contract_json(res_clf),
        expected_schema_name="p4.sandbox_execution_result",
    )
    assert roundtrip.status == ExecutionOutcomeStatus.SUCCEEDED

    # 2. Regression E2E
    ver_reg = manager.ingest_local_path(synthetic_regression_csv).version_record
    assert ver_reg is not None
    prof_reg = DatasetProfiler().profile_dataset(
        manager, dataset_id=ver_reg.dataset_id, version_id=ver_reg.version_id, target_column="price"
    )
    req_reg = build_normalized_request(
        request_id="req_sec05_reg",
        version_record=ver_reg,
        objective_original="Predict continuous house price RMSE",
        target_column="price",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.REGRESSION,
    )
    task_reg = TaskAnalyzer().assess(req_reg, prof_reg)
    spec_reg = PipelineSpecification(
        candidate_id="cand_sec05_reg",
        run_id="run_sec05_reg",
        dataset_reference=ver_reg.to_f3_reference(),
        target_column="price",
        task_type=PipelineTaskType.REGRESSION,
        columns=ColumnGroupSpec(
            numerical_columns=("area_sqm", "rooms", "building_age"),
            categorical_columns=("material",),
        ),
        preprocessing=PreprocessingSpec(
            enabled=True,
            numerical_steps=(
                StepSpec(component_id="num_imputer_mean"),
                StepSpec(component_id="scaler_robust"),
            ),
            categorical_steps=(
                StepSpec(component_id="cat_imputer_most_frequent"),
                StepSpec(component_id="encoder_onehot", params={"sparse_output": False}),
            ),
        ),
        estimator=EstimatorSpec(component_id="reg_ridge", params={"alpha": 1.0}),
    )
    res_reg = sbx.execute(
        SandboxExecutionRequest(
            run_id="run_sec05_reg",
            candidate_id="cand_sec05_reg",
            correlation_id="corr_sec05_reg",
            spec=spec_reg,
            dataset_profile=prof_reg,
            task_assessment=task_reg,
            dataset_relative_path=ver_reg.storage_locator,
            training_context=TrainingContextReference(
                target_column="price",
                task_type=PipelineTaskType.REGRESSION,
                evaluation_metric="rmse",
            ),
            policy=SandboxExecutionPolicy(image=settings.approved_image),
        )
    )
    assert res_reg.status == ExecutionOutcomeStatus.SUCCEEDED
    assert res_reg.worker_output["estimator_id"] == "reg_ridge"


@pytest.mark.docker
@pytest.mark.integration
def test_live_docker_sandbox_p3_in_container_feasibility_gate(
    isolated_workspace: ManagedWorkspace,
    synthetic_classification_csv: Path,
) -> None:
    """Opt-in live Docker test verifying Option A P3-in-sandbox feasibility gate."""
    repo_root = Path(__file__).resolve().parents[2]
    build_proc = subprocess.run(
        [
            "docker",
            "build",
            "-f",
            str(repo_root / "docker" / "sandbox.Dockerfile"),
            "-t",
            "agentic-automl-sandbox:latest",
            str(repo_root),
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert build_proc.returncode == 0, build_proc.stderr

    manager = DatasetManager(isolated_workspace)
    ver = manager.ingest_local_path(synthetic_classification_csv).version_record
    assert ver is not None
    profile = DatasetProfiler().profile_dataset(
        manager, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="churn"
    )
    req = build_normalized_request(
        request_id="req_docker_live",
        version_record=ver,
        objective_original="Predict binary churn classification",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, profile)
    spec = PipelineSpecification(
        candidate_id="cand_docker_live",
        run_id="run_docker_live",
        dataset_reference=ver.to_f3_reference(),
        target_column="churn",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        columns=ColumnGroupSpec(
            numerical_columns=("tenure_months", "monthly_spend"),
            categorical_columns=("plan_tier", "region"),
        ),
        preprocessing=PreprocessingSpec(
            enabled=True,
            numerical_steps=(StepSpec(component_id="num_imputer_median"),),
            categorical_steps=(StepSpec(component_id="encoder_onehot"),),
        ),
        estimator=EstimatorSpec(component_id="clf_random_forest", params={"n_estimators": 20}),
    )
    settings = SandboxSettings()
    sbx = SandboxManager(isolated_workspace, settings, adapter=DockerCliSandboxAdapter(settings))
    res = sbx.execute(
        SandboxExecutionRequest(
            run_id="run_docker_live",
            candidate_id="cand_docker_live",
            correlation_id="corr_docker_live",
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
    )
    assert res.status == ExecutionOutcomeStatus.SUCCEEDED
    assert res.cleanup_status == CleanupStatus.SUCCEEDED
    assert res.effective_limits is not None
    assert res.effective_limits.verified_by_runtime is True
    assert res.effective_limits.network_disabled is True
    assert res.worker_output["status"] == "succeeded"
