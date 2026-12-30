"""Tests for P2.3 — Optional post-transform feature selection and unfitted boundary (XIV-72)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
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
def test_feature_selection_placement_and_unfitted_leakage_boundary(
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
        request_id="req_p2_3",
        version_record=ver,
        objective_original="Predict churn classification",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, profile)

    # Without feature selection -> ColumnTransformer directly.
    no_fs_spec = PipelineSpecification(
        candidate_id="cand_nofs",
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
            feature_selection=None,
        ),
        estimator=EstimatorSpec(component_id="clf_random_forest"),
    )
    no_fs_art = build_preprocessor(no_fs_spec, dataset_profile=profile, task_assessment=task)
    assert no_fs_art.result.status == ConstructionStatus.SUCCEEDED
    assert isinstance(no_fs_art.preprocessor, ColumnTransformer)

    # With feature selection -> Pipeline([column_transformer, feature_selection]) and unfitted.
    fs_spec = no_fs_spec.model_copy(
        update={
            "preprocessing": no_fs_spec.preprocessing.model_copy(
                update={
                    "feature_selection": StepSpec(
                        component_id="selector_select_k_best",
                        params={"k": 3, "score_func": "f_classif"},
                    )
                }
            )
        }
    )
    fs_art = build_preprocessor(fs_spec, dataset_profile=profile, task_assessment=task)
    assert fs_art.result.status == ConstructionStatus.SUCCEEDED
    assert isinstance(fs_art.preprocessor, Pipeline)
    assert [name for name, _ in fs_art.preprocessor.steps] == [
        "column_transformer",
        "feature_selection",
    ]
    selector = fs_art.preprocessor.named_steps["feature_selection"]
    assert not hasattr(selector, "scores_")

    # Verify M1 can fit inside training fold only without prior fitted state.
    df = pd.read_csv(synthetic_classification_csv)
    train_df = df.iloc[:14]
    val_df = df.iloc[14:]
    X_train = train_df.drop(columns=["churn"])
    y_train = train_df["churn"]
    X_val = val_df.drop(columns=["churn"])
    transformed_train = fs_art.preprocessor.fit_transform(X_train, y_train)
    transformed_val = fs_art.preprocessor.transform(X_val)
    assert transformed_train.shape[1] == 3
    assert transformed_val.shape[1] == 3
