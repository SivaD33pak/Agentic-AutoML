"""Tests for P3.1 — Registry-backed estimator factory and fresh instance isolation (XIV-75)."""

from __future__ import annotations

import pytest

from agentic_automl.pipelines import (
    EstimatorSpec,
    PipelineError,
    PipelineErrorCode,
    PipelineTaskType,
    get_default_registry,
    instantiate_estimator,
)


@pytest.mark.unit
def test_instantiate_estimator_fresh_instances_and_rejects_unknown_or_mismatched() -> None:
    reg = get_default_registry()
    est_a, applied_a = instantiate_estimator(
        EstimatorSpec(component_id="clf_random_forest", params={"n_estimators": 25}),
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        random_state=42,
        registry=reg,
    )
    est_b, _ = instantiate_estimator(
        EstimatorSpec(component_id="clf_random_forest", params={"n_estimators": 25}),
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        random_state=42,
        registry=reg,
    )
    assert est_a is not est_b
    assert applied_a["n_estimators"] == 25
    assert applied_a["random_state"] == 42

    # Non-estimator role rejected.
    with pytest.raises(PipelineError) as exc_role:
        instantiate_estimator(
            EstimatorSpec(component_id="scaler_standard"),
            task_type=PipelineTaskType.REGRESSION,
            random_state=42,
            registry=reg,
        )
    assert exc_role.value.error_info.code == PipelineErrorCode.INVALID_ROLE.value

    # Task mismatch rejected.
    with pytest.raises(PipelineError) as exc_task:
        instantiate_estimator(
            EstimatorSpec(component_id="reg_ridge"),
            task_type=PipelineTaskType.BINARY_CLASSIFICATION,
            random_state=42,
            registry=reg,
        )
    assert exc_task.value.error_info.code == PipelineErrorCode.TASK_INCOMPATIBLE.value
