"""T1.3 — Dynamic Pipeline Registry, Construction & P4 Validation Policy Tests (XIV-151)."""

from __future__ import annotations

from pathlib import Path

import pytest
from sklearn.base import clone
from sklearn.preprocessing import FunctionTransformer

from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import DatasetReference, ErrorCategory
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.pipelines import (
    ColumnGroupSpec,
    ComponentMetadata,
    ComponentRegistry,
    ComponentRole,
    EstimatorSpec,
    PipelineErrorCode,
    PipelineSpecification,
    PipelineTaskType,
    PreprocessingSpec,
    StepSpec,
    build_and_assemble_pipeline,
    get_default_registry,
    validate_pipeline_specification,
)
from agentic_automl.sandbox import (
    ResourceLimits,
    SandboxExecutionPolicy,
    SandboxExecutionRequest,
    SandboxMount,
    SandboxSettings,
    TrainingContextReference,
    validate_execution_policy,
    validate_pipeline_artifact,
)


def _prepare_mixed_task(
    workspace: ManagedWorkspace, csv_path: Path, *, target: str = "churn"
):
    dm = DatasetManager(workspace)
    intake = dm.ingest_local_path(csv_path)
    assert intake.version_record is not None
    ver = intake.version_record
    profile = DatasetProfiler().profile_dataset(
        dm, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column=target
    )
    req = build_normalized_request(
        request_id="req_t13",
        version_record=ver,
        objective_original="Predict churn",
        target_column=target,
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, profile)
    return dm, ver, profile, task


def _valid_clf_spec(ver: DatasetReference, *, est_id: str = "clf_logistic_regression"):
    return PipelineSpecification(
        candidate_id="cand_t13_001",
        run_id="run_t13_001",
        task_id="task_t13_001",
        dataset_reference=ver,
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
                StepSpec(
                    component_id="encoder_onehot", params={"sparse_output": False}
                ),
            ),
        ),
        estimator=EstimatorSpec(component_id=est_id),
        random_state=42,
    )


def test_p1_registry_lookup_constraints_and_duplicate_rejection() -> None:
    reg = get_default_registry()
    assert reg.has("clf_logistic_regression")
    assert reg.has("reg_ridge")
    assert not reg.has("nonexistent_custom_model")

    meta = reg.get("clf_logistic_regression")
    assert meta.role == ComponentRole.ESTIMATOR
    assert PipelineTaskType.BINARY_CLASSIFICATION in meta.supported_tasks

    sample_meta = meta.model_copy()
    custom = ComponentRegistry((sample_meta,), class_map={"clf_logistic_regression": object})
    assert custom.has("clf_logistic_regression")
    with pytest.raises(ValueError, match="Duplicate component_id"):
        ComponentRegistry((sample_meta, sample_meta))


def test_p1_spec_validation_rejects_unsupported_combinations_and_ordering(
    isolated_workspace: ManagedWorkspace, synthetic_classification_csv: Path
) -> None:
    _, _, profile, task = _prepare_mixed_task(isolated_workspace, synthetic_classification_csv)

    # 1. Valid spec passes
    good = _valid_clf_spec(profile.dataset_reference)
    res_good = validate_pipeline_specification(
        good, dataset_profile=profile, task_assessment=task
    )
    assert res_good.valid is True

    # 2. Unlisted estimator rejected
    bad_est = good.model_copy(
        update={"estimator": EstimatorSpec(component_id="unlisted_xgb_model")}
    )
    res_est = validate_pipeline_specification(
        bad_est, dataset_profile=profile, task_assessment=task
    )
    assert res_est.valid is False
    assert any(e.code == PipelineErrorCode.UNKNOWN_COMPONENT.value for e in res_est.errors)

    # 3. Regression estimator on classification task rejected
    wrong_task_est = good.model_copy(
        update={"estimator": EstimatorSpec(component_id="reg_linear_regression")}
    )
    res_task = validate_pipeline_specification(
        wrong_task_est, dataset_profile=profile, task_assessment=task
    )
    assert res_task.valid is False

    # 4. Scaler placed BEFORE imputer rejected (invalid ordering)
    bad_order = good.model_copy(
        update={
            "preprocessing": PreprocessingSpec(
                enabled=True,
                numerical_steps=(
                    StepSpec(component_id="scaler_standard"),
                    StepSpec(component_id="num_imputer_median"),
                ),
                categorical_steps=good.preprocessing.categorical_steps,
            )
        }
    )
    res_order = validate_pipeline_specification(
        bad_order, dataset_profile=profile, task_assessment=task
    )
    assert res_order.valid is False

    # 5. Categorical column without encoder rejected
    no_encoder = good.model_copy(
        update={
            "preprocessing": PreprocessingSpec(
                enabled=True,
                numerical_steps=good.preprocessing.numerical_steps,
                categorical_steps=(
                    StepSpec(component_id="cat_imputer_most_frequent"),
                ),
            )
        }
    )
    res_enc = validate_pipeline_specification(
        no_encoder, dataset_profile=profile, task_assessment=task
    )
    assert res_enc.valid is False

    # 6. Invalid hyperparameter (bool passed where int expected or negative n_estimators)
    bad_param = good.model_copy(
        update={
            "estimator": EstimatorSpec(
                component_id="clf_random_forest",
                params={"n_estimators": -5},
            )
        }
    )
    res_param = validate_pipeline_specification(
        bad_param, dataset_profile=profile, task_assessment=task
    )
    assert res_param.valid is False
    assert any(e.code == PipelineErrorCode.INVALID_PARAMETER.value for e in res_param.errors)


def test_p4_artifact_validator_and_policy_enforcer_block_unsafe_inputs(
    isolated_workspace: ManagedWorkspace, synthetic_classification_csv: Path
) -> None:
    _, _, profile, task = _prepare_mixed_task(isolated_workspace, synthetic_classification_csv)
    spec = _valid_clf_spec(profile.dataset_reference)
    assembled = build_and_assemble_pipeline(
        spec, dataset_profile=profile, task_assessment=task
    )
    assert assembled.pipeline is not None

    ok_report = validate_pipeline_artifact(
        assembled, dataset_profile=profile, task_assessment=task
    )
    assert ok_report.valid is True

    # Non-structured raw callable/dict rejected before execution
    raw_report = validate_pipeline_artifact(
        {"code": "import os; os.system('whoami')"},
        dataset_profile=profile,
        task_assessment=task,
    )
    assert raw_report.valid is False

    # Disallowed FunctionTransformer injected into pipeline object rejected
    tampered_pipe = clone(assembled.pipeline)
    tampered_pipe.steps[0] = ("preprocessor", FunctionTransformer())
    tampered_art = type(assembled)(
        pipeline=tampered_pipe,
        result=assembled.result,
        spec=assembled.spec,
        preprocessing_result=assembled.preprocessing_result,
    )
    tampered_report = validate_pipeline_artifact(
        tampered_art, dataset_profile=profile, task_assessment=task
    )
    assert tampered_report.valid is False

    # validate_execution_policy rejects unsafe network, mounts, secrets in env, excessive limits
    sbx_settings = SandboxSettings()
    base_ctx = TrainingContextReference(
        target_column="churn",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        evaluation_metric="f1",
    )

    unsafe_net = SandboxExecutionRequest(
        run_id="run_t13_001",
        candidate_id="cand_t13_001",
        correlation_id="corr_t13_001",
        spec=spec,
        dataset_profile=profile,
        task_assessment=task,
        policy=SandboxExecutionPolicy(
            image=sbx_settings.approved_image, network_disabled=False
        ),
        training_context=base_ctx,
    )
    rep_net = validate_execution_policy(
        unsafe_net, workspace=isolated_workspace, settings=sbx_settings
    )
    assert rep_net.allowed is False

    unsafe_mount = SandboxExecutionRequest(
        run_id="run_t13_001",
        candidate_id="cand_t13_001",
        correlation_id="corr_t13_001",
        spec=spec,
        dataset_profile=profile,
        task_assessment=task,
        policy=SandboxExecutionPolicy(
            image=sbx_settings.approved_image,
            mounts=(
                SandboxMount(host_relative_path="privacy/mappings", container_path="/mnt/p"),
            ),
        ),
        training_context=base_ctx,
    )
    rep_mount = validate_execution_policy(
        unsafe_mount, workspace=isolated_workspace, settings=sbx_settings
    )
    assert rep_mount.allowed is False

    unsafe_env = SandboxExecutionRequest(
        run_id="run_t13_001",
        candidate_id="cand_t13_001",
        correlation_id="corr_t13_001",
        spec=spec,
        dataset_profile=profile,
        task_assessment=task,
        policy=SandboxExecutionPolicy(
            image=sbx_settings.approved_image,
            env_vars={"SECRET_API_KEY": "nope"},
        ),
        training_context=base_ctx,
    )
    rep_env = validate_execution_policy(
        unsafe_env, workspace=isolated_workspace, settings=sbx_settings
    )
    assert rep_env.allowed is False

    excessive_limits = SandboxExecutionRequest(
        run_id="run_t13_001",
        candidate_id="cand_t13_001",
        correlation_id="corr_t13_001",
        spec=spec,
        dataset_profile=profile,
        task_assessment=task,
        policy=SandboxExecutionPolicy(
            image=sbx_settings.approved_image,
            limits=ResourceLimits(memory_mb=16_384),
        ),
        training_context=base_ctx,
    )
    rep_lim = validate_execution_policy(
        excessive_limits, workspace=isolated_workspace, settings=sbx_settings
    )
    assert rep_lim.allowed is False

    # Verify unused ComponentMetadata import is valid type check
    assert isinstance(get_default_registry().get("clf_logistic_regression"), ComponentMetadata)
    assert ErrorCategory.VALIDATION.value == "validation"
