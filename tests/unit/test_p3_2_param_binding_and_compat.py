"""Tests for P3.2 — Validated parameter binding and P1/P2 consistency checks (XIV-76)."""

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
    AssemblyStatus,
    ColumnGroupSpec,
    EstimatorSpec,
    PipelineErrorCode,
    PipelineSpecification,
    PipelineTaskType,
    PreprocessingSpec,
    StepSpec,
    assemble_model_pipeline,
    build_preprocessor,
)


@pytest.mark.unit
def test_assembly_rejects_stale_or_mismatched_p2_result_and_blocked_d3(
    isolated_workspace: ManagedWorkspace,
    synthetic_regression_csv: Path,
) -> None:
    manager = DatasetManager(isolated_workspace)
    ver = manager.ingest_local_path(synthetic_regression_csv).version_record
    assert ver is not None
    profile = DatasetProfiler().profile_dataset(
        manager, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="price"
    )
    req = build_normalized_request(
        request_id="req_p3_2",
        version_record=ver,
        objective_original="Predict continuous house price RMSE",
        target_column="price",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.REGRESSION,
    )
    task = TaskAnalyzer().assess(req, profile)

    spec = PipelineSpecification(
        candidate_id="cand_reg_01",
        dataset_reference=ver.to_f3_reference(),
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
                StepSpec(component_id="scaler_standard"),
            ),
            categorical_steps=(
                StepSpec(component_id="cat_imputer_most_frequent"),
                StepSpec(component_id="encoder_onehot", params={"sparse_output": False}),
            ),
        ),
        estimator=EstimatorSpec(component_id="reg_ridge", params={"alpha": 3.5}),
    )
    prep = build_preprocessor(spec, dataset_profile=profile, task_assessment=task)
    assert prep.preprocessor is not None

    # Mismatched candidate_id between spec and P2 result must be rejected.
    stale_spec = spec.model_copy(update={"candidate_id": "cand_other"})
    bad = assemble_model_pipeline(
        stale_spec,
        preprocessing=prep,
        dataset_profile=profile,
        task_assessment=task,
    )
    assert bad.result.status == AssemblyStatus.FAILED
    assert bad.pipeline is None
    assert any(e.code == PipelineErrorCode.CONFIG_MISMATCH.value for e in bad.result.errors)

    # Blocked D3 task must be rejected (classification requested on continuous regression target).
    blocked_req = build_normalized_request(
        request_id="req_p3_2_blk",
        version_record=ver,
        objective_original="Predict binary classification on price",
        target_column="price",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    blocked_task = TaskAnalyzer().assess(blocked_req, profile)
    bad_d3 = assemble_model_pipeline(
        spec,
        preprocessing=prep,
        dataset_profile=profile,
        task_assessment=blocked_task,
    )
    assert bad_d3.result.status == AssemblyStatus.FAILED
    assert any(e.code == PipelineErrorCode.TASK_NOT_READY.value for e in bad_d3.result.errors)
