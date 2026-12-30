"""Tests for P4.1 — Independent pipeline artifact validator (XIV-80)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.pipelines import (
    AssembledPipelineArtifact,
    ColumnGroupSpec,
    EstimatorSpec,
    PipelineSpecification,
    PipelineTaskType,
    PreprocessingSpec,
    StepSpec,
    build_and_assemble_pipeline,
)
from agentic_automl.sandbox import is_sklearn_object_fitted, validate_pipeline_artifact


def _build_valid_clf(workspace: ManagedWorkspace, csv_path: Path):
    manager = DatasetManager(workspace)
    ver = manager.ingest_local_path(csv_path).version_record
    assert ver is not None
    profile = DatasetProfiler().profile_dataset(
        manager, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="churn"
    )
    req = build_normalized_request(
        request_id="req_p4_1",
        version_record=ver,
        objective_original="Predict churn binary classification",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, profile)
    spec = PipelineSpecification(
        candidate_id="cand_p4_1",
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
        ),
        estimator=EstimatorSpec(component_id="clf_logistic_regression", params={"C": 0.5}),
    )
    artifact = build_and_assemble_pipeline(spec, dataset_profile=profile, task_assessment=task)
    return profile, task, artifact


@pytest.mark.unit
def test_p4_validator_accepts_valid_unfitted_and_rejects_code_voting_fitted_tampering(
    isolated_workspace: ManagedWorkspace,
    synthetic_classification_csv: Path,
) -> None:
    profile, task, artifact = _build_valid_clf(isolated_workspace, synthetic_classification_csv)

    ok_report = validate_pipeline_artifact(
        artifact, dataset_profile=profile, task_assessment=task
    )
    assert ok_report.valid is True
    assert ok_report.failure_reasons == ()

    # 1. Arbitrary Python code / dict / callable must be rejected.
    for bad_input in ("import os; os.system('id')", b"picklebytes", {"pipeline": 1}, lambda x: x):
        bad_type_report = validate_pipeline_artifact(
            bad_input, dataset_profile=profile, task_assessment=task
        )
        assert bad_type_report.valid is False

    # 2. Tampered fitted pipeline rejected.
    assert artifact.pipeline is not None
    df = pd.read_csv(synthetic_classification_csv)
    artifact.pipeline.fit(df.drop(columns=["churn"]), df["churn"])
    assert is_sklearn_object_fitted(artifact.pipeline) is True
    fitted_report = validate_pipeline_artifact(
        artifact, dataset_profile=profile, task_assessment=task
    )
    assert fitted_report.valid is False
    assert any("fitted" in reason.lower() for reason in fitted_report.failure_reasons)

    # 3. Dynamically composed VotingClassifier / FunctionTransformer injected -> rejected.
    fresh = build_and_assemble_pipeline(
        artifact.spec, dataset_profile=profile, task_assessment=task
    )
    assert fresh.pipeline is not None
    voting_pipe = Pipeline(
        [
            ("preprocessor", fresh.pipeline.named_steps["preprocessor"]),
            ("estimator", VotingClassifier([("lr", LogisticRegression())])),
        ]
    )
    tampered_voting = AssembledPipelineArtifact(
        pipeline=voting_pipe,
        result=fresh.result,
        spec=fresh.spec,
        preprocessing_result=fresh.preprocessing_result,
    )
    voting_report = validate_pipeline_artifact(
        tampered_voting, dataset_profile=profile, task_assessment=task
    )
    assert voting_report.valid is False

    fn_pipe = Pipeline(
        [
            ("preprocessor", FunctionTransformer()),
            ("estimator", fresh.pipeline.named_steps["estimator"]),
        ]
    )
    tampered_fn = AssembledPipelineArtifact(
        pipeline=fn_pipe,
        result=fresh.result,
        spec=fresh.spec,
        preprocessing_result=fresh.preprocessing_result,
    )
    fn_report = validate_pipeline_artifact(
        tampered_fn, dataset_profile=profile, task_assessment=task
    )
    assert fn_report.valid is False
