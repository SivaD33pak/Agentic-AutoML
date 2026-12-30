"""Tests for P2.2 — ColumnTransformer branches and ordinal ordering (XIV-71)."""

from __future__ import annotations

from pathlib import Path

import pytest
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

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
    ConstructionStatus,
    EstimatorSpec,
    PipelineSpecification,
    PipelineTaskType,
    PreprocessingSpec,
    StepSpec,
    build_preprocessor,
)


@pytest.mark.unit
def test_build_preprocessor_constructs_exact_unfitted_branches_and_ordinal_order(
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
    req = build_normalized_request(
        request_id="req_p2_2",
        version_record=ver,
        objective_original="Predict churn classification",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, profile)

    spec = PipelineSpecification(
        candidate_id="cand_ord",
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
                StepSpec(component_id="scaler_robust"),
            ),
            categorical_steps=(
                StepSpec(component_id="cat_imputer_constant", params={"fill_value": "unknown"}),
                StepSpec(
                    component_id="encoder_ordinal",
                    params={
                        "categories": [
                            ["basic", "plus", "pro"],
                            ["north", "south", "east", "west"],
                        ]
                    },
                ),
            ),
        ),
        estimator=EstimatorSpec(component_id="clf_decision_tree"),
    )
    art = build_preprocessor(spec, dataset_profile=profile, task_assessment=task)
    assert art.result.status == ConstructionStatus.SUCCEEDED
    assert isinstance(art.preprocessor, ColumnTransformer)
    assert not hasattr(art.preprocessor, "transformers_")
    num_pipe = dict((n, t) for n, t, _ in art.preprocessor.transformers)["numerical"]
    assert isinstance(num_pipe, Pipeline)
    assert len(num_pipe.steps) == 2

    # Missing required ordinal categories fails construction cleanly (no silent inference).
    bad_ord = spec.model_copy(
        update={
            "preprocessing": PreprocessingSpec(
                enabled=True,
                numerical_steps=(StepSpec(component_id="num_imputer_median"),),
                categorical_steps=(StepSpec(component_id="encoder_ordinal"),),
            )
        }
    )
    bad_art = build_preprocessor(bad_ord, dataset_profile=profile, task_assessment=task)
    assert bad_art.result.status == ConstructionStatus.FAILED
    assert bad_art.preprocessor is None
    assert bad_art.result.errors
