"""Tests for P1.1 — Versioned structured pipeline specification contracts (XIV-65)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agentic_automl.contracts import (
    DatasetReference,
    deserialize_contract_json,
    serialize_contract_json,
)
from agentic_automl.pipelines import (
    PIPELINE_SCHEMA_VERSION,
    REGISTRY_VERSION,
    ColumnGroupSpec,
    EstimatorSpec,
    PipelineSpecification,
    PipelineTaskType,
    PreprocessingSpec,
    StepSpec,
)


def _sample_dataset_ref() -> DatasetReference:
    return DatasetReference(
        dataset_id="ds_p1_test",
        dataset_version="v1",
        fingerprint_sha256="a" * 64,
        row_count=20,
        column_count=5,
    )


@pytest.mark.unit
def test_pipeline_specification_roundtrip_and_canonical_hash() -> None:
    spec_a = PipelineSpecification(
        candidate_id="cand_001",
        run_id="run_001",
        task_id="task_001",
        dataset_reference=_sample_dataset_ref(),
        target_column="churn",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        columns=ColumnGroupSpec(
            numerical_columns=("tenure_months", "monthly_spend"),
            categorical_columns=("plan_tier", "region"),
        ),
        preprocessing=PreprocessingSpec(
            enabled=True,
            numerical_steps=(
                StepSpec(component_id="num_imputer_median", params={"add_indicator": False}),
                StepSpec(component_id="scaler_standard", params={"with_mean": True}),
            ),
            categorical_steps=(
                StepSpec(component_id="cat_imputer_most_frequent"),
                StepSpec(component_id="encoder_onehot", params={"sparse_output": False}),
            ),
            feature_selection=StepSpec(
                component_id="selector_variance_threshold", params={"threshold": 0.0}
            ),
        ),
        estimator=EstimatorSpec(
            component_id="clf_logistic_regression",
            params={"max_iter": 1000, "C": 1.0},
        ),
        random_state=42,
    )
    # Same params supplied in different insertion order yield identical canonical JSON & hash.
    spec_b = PipelineSpecification(
        candidate_id="cand_002",
        dataset_reference=_sample_dataset_ref(),
        target_column="churn",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        columns=ColumnGroupSpec(
            numerical_columns=("tenure_months", "monthly_spend"),
            categorical_columns=("plan_tier", "region"),
        ),
        preprocessing=PreprocessingSpec(
            enabled=True,
            numerical_steps=(
                StepSpec(component_id="num_imputer_median", params={"add_indicator": False}),
                StepSpec(component_id="scaler_standard", params={"with_mean": True}),
            ),
            categorical_steps=(
                StepSpec(component_id="cat_imputer_most_frequent"),
                StepSpec(component_id="encoder_onehot", params={"sparse_output": False}),
            ),
            feature_selection=StepSpec(
                component_id="selector_variance_threshold", params={"threshold": 0.0}
            ),
        ),
        estimator=EstimatorSpec(
            component_id="clf_logistic_regression",
            params={"C": 1.0, "max_iter": 1000},
        ),
        random_state=42,
    )

    assert spec_a.spec_version == PIPELINE_SCHEMA_VERSION
    assert spec_a.registry_version == REGISTRY_VERSION
    assert spec_a.canonical_json() == spec_b.canonical_json()
    assert spec_a.config_hash() == spec_b.config_hash()

    raw_json = serialize_contract_json(spec_a)
    restored = deserialize_contract_json(
        PipelineSpecification,
        raw_json,
        expected_schema_name="p1.pipeline_specification",
    )
    assert restored == spec_a


@pytest.mark.unit
def test_pipeline_specification_rejects_dag_ensembles_callables_and_overlap() -> None:
    # Reject DAG/arbitrary code/composed-ensemble extra fields.
    for extra_key, extra_val in (
        ("nodes", ["a", "b"]),
        ("edges", [["a", "b"]]),
        ("voting_estimators", ["clf_knn"]),
        ("stacking_estimators", ["clf_svc"]),
        ("python_code", "import os"),
    ):
        with pytest.raises(ValidationError):
            PipelineSpecification(
                candidate_id="cand_bad",
                dataset_reference=_sample_dataset_ref(),
                target_column="churn",
                task_type=PipelineTaskType.BINARY_CLASSIFICATION,
                columns=ColumnGroupSpec(numerical_columns=("x",)),
                estimator=EstimatorSpec(component_id="clf_logistic_regression"),
                **{extra_key: extra_val},
            )

    # Reject target column inside feature groups.
    with pytest.raises(ValidationError):
        PipelineSpecification(
            candidate_id="cand_target_leak",
            dataset_reference=_sample_dataset_ref(),
            target_column="churn",
            task_type=PipelineTaskType.BINARY_CLASSIFICATION,
            columns=ColumnGroupSpec(numerical_columns=("x", "churn")),
            estimator=EstimatorSpec(component_id="clf_logistic_regression"),
        )

    # Reject overlapping numerical/categorical columns and empty feature assignment.
    with pytest.raises(ValidationError):
        ColumnGroupSpec(numerical_columns=("a",), categorical_columns=("a",))
    with pytest.raises(ValidationError):
        ColumnGroupSpec(numerical_columns=(), categorical_columns=())

    # Reject callable or deeply nested params, and steps when preprocessing is disabled.
    with pytest.raises(ValidationError):
        EstimatorSpec(component_id="clf_logistic_regression", params={"fn": lambda x: x})
    with pytest.raises(ValidationError):
        PreprocessingSpec(
            enabled=False,
            numerical_steps=(StepSpec(component_id="scaler_standard"),),
        )
