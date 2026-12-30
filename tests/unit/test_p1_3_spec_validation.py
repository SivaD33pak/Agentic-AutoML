"""Tests for P1.3 — Deterministic specification and compatibility validation (XIV-67)."""

from __future__ import annotations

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
    PipelineErrorCode,
    PipelineSpecification,
    PipelineTaskType,
    PreprocessingSpec,
    StepSpec,
    validate_pipeline_specification,
)


def _prepare_classification_context(
    workspace: ManagedWorkspace,
    csv_path: Path,
):
    manager = DatasetManager(workspace)
    ver = manager.ingest_local_path(csv_path).version_record
    assert ver is not None
    profile = DatasetProfiler().profile_dataset(
        manager,
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        target_column="churn",
    )
    req = build_normalized_request(
        request_id="req_p1_val",
        version_record=ver,
        objective_original="Predict binary churn classification",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, profile)
    assert task.is_planning_ready is True
    return ver, profile, task


@pytest.mark.unit
def test_validation_accepts_valid_spec_and_emits_provenance(
    isolated_workspace: ManagedWorkspace,
    synthetic_classification_csv: Path,
) -> None:
    ver, profile, task = _prepare_classification_context(
        isolated_workspace, synthetic_classification_csv
    )
    spec = PipelineSpecification(
        candidate_id="cand_valid_01",
        run_id="run_01",
        dataset_reference=ver.to_f3_reference(),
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
            feature_selection=StepSpec(
                component_id="selector_select_k_best",
                params={"k": 2, "score_func": "f_classif"},
            ),
        ),
        estimator=EstimatorSpec(component_id="clf_random_forest", params={"n_estimators": 50}),
    )
    res = validate_pipeline_specification(spec, dataset_profile=profile, task_assessment=task)
    assert res.valid is True
    assert res.errors == ()
    assert res.provenance is not None
    assert res.provenance.config_hash == spec.config_hash()
    assert "scikit-learn" in res.provenance.dependency_versions


@pytest.mark.unit
def test_validation_rejects_blocked_d3_versions_roles_tasks_params_and_sparse_mismatch(
    isolated_workspace: ManagedWorkspace,
    synthetic_classification_csv: Path,
) -> None:
    ver, profile, task = _prepare_classification_context(
        isolated_workspace, synthetic_classification_csv
    )
    base_spec = PipelineSpecification(
        candidate_id="cand_base",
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

    # 1. Blocked D3 assessment rejected.
    blocked_req = build_normalized_request(
        request_id="req_blk",
        version_record=ver,
        objective_original="Predict continuous price RMSE",
        target_column="churn",
        target_confirmed_by_user=True,
    )
    blocked_task = TaskAnalyzer().assess(blocked_req, profile)
    r_blocked = validate_pipeline_specification(
        base_spec, dataset_profile=profile, task_assessment=blocked_task
    )
    assert r_blocked.valid is False
    assert any(e.code == PipelineErrorCode.TASK_NOT_READY.value for e in r_blocked.errors)

    # 2. Unsupported schema version & registry version rejected.
    r_ver = validate_pipeline_specification(
        base_spec.model_copy(update={"spec_version": "9.9", "registry_version": "p1-9.9"}),
        dataset_profile=profile,
        task_assessment=task,
    )
    codes_ver = {e.code for e in r_ver.errors}
    assert PipelineErrorCode.UNSUPPORTED_SCHEMA_VERSION.value in codes_ver
    assert PipelineErrorCode.UNSUPPORTED_REGISTRY_VERSION.value in codes_ver

    # 3. Unknown component, wrong role, task mismatch, and bool-as-int parameter rejected.
    bad_est_spec = base_spec.model_copy(
        update={
            "estimator": EstimatorSpec(
                component_id="reg_ridge",
                params={"alpha": True, "unknown_param": 1},
            ),
            "preprocessing": PreprocessingSpec(
                enabled=True,
                numerical_steps=(
                    StepSpec(component_id="scaler_standard"),
                    StepSpec(component_id="num_imputer_mean"),
                ),
                categorical_steps=(StepSpec(component_id="scaler_minmax"),),
                feature_selection=StepSpec(
                    component_id="selector_select_k_best",
                    params={"k": True, "score_func": "f_regression"},
                ),
            ),
        }
    )
    r_bad = validate_pipeline_specification(
        bad_est_spec, dataset_profile=profile, task_assessment=task
    )
    assert r_bad.valid is False
    bad_codes = {e.code for e in r_bad.errors}
    assert PipelineErrorCode.TASK_INCOMPATIBLE.value in bad_codes
    assert PipelineErrorCode.INVALID_PARAMETER.value in bad_codes
    assert PipelineErrorCode.INVALID_ROLE.value in bad_codes
    assert PipelineErrorCode.COMPATIBILITY_FAILED.value in bad_codes

    # 4. Sparse OneHotEncoder with HistGradientBoostingClassifier rejected.
    hgb_sparse_spec = base_spec.model_copy(
        update={
            "preprocessing": PreprocessingSpec(
                enabled=True,
                numerical_steps=(StepSpec(component_id="num_imputer_mean"),),
                categorical_steps=(
                    StepSpec(component_id="encoder_onehot", params={"sparse_output": True}),
                ),
            ),
            "estimator": EstimatorSpec(component_id="clf_hist_gradient_boosting"),
        }
    )
    r_sparse = validate_pipeline_specification(
        hgb_sparse_spec, dataset_profile=profile, task_assessment=task
    )
    assert r_sparse.valid is False
    assert any(e.code == PipelineErrorCode.COMPATIBILITY_FAILED.value for e in r_sparse.errors)

    # 5. Unmapped column or type mismatch rejected.
    unmapped_spec = base_spec.model_copy(
        update={
            "columns": ColumnGroupSpec(
                numerical_columns=("plan_tier",),
                categorical_columns=("region",),
            )
        }
    )
    r_cols = validate_pipeline_specification(
        unmapped_spec, dataset_profile=profile, task_assessment=task
    )
    assert r_cols.valid is False
    assert any(e.code == PipelineErrorCode.COLUMN_MAPPING_INVALID.value for e in r_cols.errors)
