"""Tests for P2.1 — Schema-driven column mapping and unmapped/incompatible rejection (XIV-70)."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import DatasetManager, DatasetProfiler, LogicalColumnType
from agentic_automl.pipelines import (
    ColumnGroupSpec,
    EstimatorSpec,
    PipelineError,
    PipelineErrorCode,
    PipelineSpecification,
    PipelineTaskType,
    map_dataset_columns,
)
from agentic_automl.pipelines.schemas import PreprocessingSpec, StepSpec


@pytest.mark.unit
def test_map_dataset_columns_preserves_order_and_rejects_unmapped_or_incompatible(
    isolated_workspace: ManagedWorkspace,
    synthetic_classification_csv: Path,
) -> None:
    manager = DatasetManager(isolated_workspace)
    ver = manager.ingest_local_path(synthetic_classification_csv).version_record
    assert ver is not None
    profile = DatasetProfiler().profile_dataset(
        manager,
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        target_column="churn",
    )

    spec = PipelineSpecification(
        candidate_id="cand_map_ok",
        dataset_reference=ver.to_f3_reference(),
        target_column="churn",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        columns=ColumnGroupSpec(
            numerical_columns=("monthly_spend", "tenure_months"),
            categorical_columns=("region", "plan_tier"),
        ),
        preprocessing=PreprocessingSpec(
            enabled=True,
            numerical_steps=(StepSpec(component_id="num_imputer_mean"),),
            categorical_steps=(StepSpec(component_id="encoder_onehot"),),
        ),
        estimator=EstimatorSpec(component_id="clf_logistic_regression"),
    )
    mapping = map_dataset_columns(spec, profile)
    assert mapping.numerical_columns == ("monthly_spend", "tenure_months")
    assert mapping.categorical_columns == ("region", "plan_tier")
    assert mapping.column_types["monthly_spend"] == LogicalColumnType.FLOAT

    # Unmapped dataset column must be rejected (no silent dropping).
    missing_col_spec = spec.model_copy(
        update={
            "columns": ColumnGroupSpec(
                numerical_columns=("monthly_spend",),
                categorical_columns=("region", "plan_tier"),
            )
        }
    )
    with pytest.raises(PipelineError) as exc_unmapped:
        map_dataset_columns(missing_col_spec, profile)
    assert exc_unmapped.value.error_info.code == PipelineErrorCode.UNMAPPED_COLUMNS.value

    # Type-incompatible column assignment must be rejected.
    wrong_type_spec = spec.model_copy(
        update={
            "columns": ColumnGroupSpec(
                numerical_columns=("monthly_spend", "tenure_months", "plan_tier"),
                categorical_columns=("region",),
            )
        }
    )
    with pytest.raises(PipelineError) as exc_type:
        map_dataset_columns(wrong_type_spec, profile)
    assert exc_type.value.error_info.code == PipelineErrorCode.COLUMN_MAPPING_FAILED.value
