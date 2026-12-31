"""M1.2 — Schema-driven baseline PipelineSpecification builder using P1 registry."""

from __future__ import annotations

from agentic_automl.data import DatasetProfile, LogicalColumnType, TaskUnderstandingAssessment
from agentic_automl.pipelines import (
    ColumnGroupSpec,
    EstimatorSpec,
    PipelineSpecification,
    PipelineTaskType,
    PreprocessingSpec,
    StepSpec,
)

_NUMERICAL_TYPES = frozenset(
    {LogicalColumnType.INTEGER, LogicalColumnType.FLOAT, LogicalColumnType.BOOLEAN}
)


def build_baseline_pipeline_spec(
    dataset_profile: DatasetProfile,
    task_assessment: TaskUnderstandingAssessment,
    *,
    candidate_id: str,
    run_id: str | None = None,
    random_state: int = 42,
) -> PipelineSpecification:
    """Build a valid P1 baseline PipelineSpecification for classification or regression."""
    target_col = dataset_profile.confirmed_target_column
    num_cols: list[str] = []
    cat_cols: list[str] = []
    for col in dataset_profile.columns:
        if col.column_name == target_col:
            continue
        if col.logical_type in _NUMERICAL_TYPES:
            num_cols.append(col.column_name)
        else:
            cat_cols.append(col.column_name)

    d3_task = task_assessment.task_interpretation.task_type.value
    if d3_task == PipelineTaskType.BINARY_CLASSIFICATION.value:
        task_type = PipelineTaskType.BINARY_CLASSIFICATION
        estimator = EstimatorSpec(component_id="clf_logistic_regression", params={"max_iter": 1000})
    elif d3_task == PipelineTaskType.MULTICLASS_CLASSIFICATION.value:
        task_type = PipelineTaskType.MULTICLASS_CLASSIFICATION
        estimator = EstimatorSpec(component_id="clf_logistic_regression", params={"max_iter": 1000})
    else:
        task_type = PipelineTaskType.REGRESSION
        estimator = EstimatorSpec(component_id="reg_ridge", params={"alpha": 1.0})

    num_steps = (
        (
            StepSpec(component_id="num_imputer_median"),
            StepSpec(component_id="scaler_standard"),
        )
        if num_cols
        else ()
    )
    cat_steps = (
        (
            StepSpec(component_id="cat_imputer_most_frequent"),
            StepSpec(component_id="encoder_onehot", params={"sparse_output": False}),
        )
        if cat_cols
        else ()
    )

    return PipelineSpecification(
        candidate_id=candidate_id,
        run_id=run_id,
        task_id=task_assessment.task_id,
        dataset_reference=dataset_profile.dataset_reference,
        target_column=target_col,
        task_type=task_type,
        columns=ColumnGroupSpec(
            numerical_columns=tuple(num_cols),
            categorical_columns=tuple(cat_cols),
        ),
        preprocessing=PreprocessingSpec(
            enabled=True,
            numerical_steps=num_steps,
            categorical_steps=cat_steps,
        ),
        estimator=estimator,
        random_state=random_state,
    )
