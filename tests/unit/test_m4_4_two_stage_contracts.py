"""Tests for M4.4 — Two-Stage M3 Integration & Reliability Result Contracts (XIV-108)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from agentic_automl.contracts import (
    DatasetReference,
    deserialize_contract_json,
    serialize_contract_json,
)
from agentic_automl.evaluation import (
    AssessmentController,
    AssessmentStage,
    PartitionKind,
    ReliabilityAssessmentConfig,
    ReliabilityAssessmentResult,
    ReliabilityError,
    ReliabilityErrorCode,
)
from agentic_automl.pipelines import PipelineTaskType


def test_m4_two_stage_invariants_and_final_test_forbidden() -> None:
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"x1": rng.normal(size=40), "x2": rng.normal(size=40)})
    y = pd.Series((X["x1"] > 0.0).astype(int))
    pipe = Pipeline(
        [
            ("preprocessor", "passthrough"),
            ("estimator", RandomForestClassifier(n_estimators=10, random_state=42)),
        ]
    )
    pipe.fit(X, y)

    ds = DatasetReference(
        dataset_id="ds_m4_4",
        dataset_version="v1",
        fingerprint_sha256="a" * 64,
        row_count=40,
        column_count=3,
    )
    ctrl = AssessmentController()

    # FINAL_TEST partition unconditionally rejected in both pre-selection and post-selection.
    with pytest.raises(ReliabilityError) as exc_info:
        ctrl.assess_pre_selection(
            run_id="run_m4",
            candidate_id="cand_1",
            correlation_id="corr_m4",
            dataset_reference=ds,
            pipeline_config_hash="b" * 64,
            task_type=PipelineTaskType.BINARY_CLASSIFICATION,
            primary_metric="f1",
            numerical_columns=("x1", "x2"),
            fitted_pipeline=pipe,
            X_val=X,
            y_val=y,
            config=ReliabilityAssessmentConfig(
                stage=AssessmentStage.PRE_SELECTION,
                partition_kind=PartitionKind.FINAL_TEST,
                policy_triggered=True,
            ),
        )
    assert exc_info.value.error_info.code == ReliabilityErrorCode.FINAL_TEST_ACCESS_FORBIDDEN.value

    # Pre-selection requires policy_triggered=True.
    with pytest.raises(ReliabilityError):
        ctrl.assess_pre_selection(
            run_id="run_m4",
            candidate_id="cand_1",
            correlation_id="corr_m4",
            dataset_reference=ds,
            pipeline_config_hash="b" * 64,
            task_type=PipelineTaskType.BINARY_CLASSIFICATION,
            primary_metric="f1",
            numerical_columns=("x1", "x2"),
            fitted_pipeline=pipe,
            X_val=X,
            y_val=y,
            config=ReliabilityAssessmentConfig(
                stage=AssessmentStage.PRE_SELECTION,
                policy_triggered=False,
            ),
        )

    # Pre-selection runs cleanly without SHAP by default.
    pre_res = ctrl.assess_pre_selection(
        run_id="run_m4",
        candidate_id="cand_1",
        correlation_id="corr_m4",
        dataset_reference=ds,
        pipeline_config_hash="b" * 64,
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        primary_metric="f1",
        numerical_columns=("x1", "x2"),
        fitted_pipeline=pipe,
        X_val=X,
        y_val=y,
    )
    assert pre_res.stage == AssessmentStage.PRE_SELECTION
    assert pre_res.can_select_candidate is False
    assert pre_res.reopens_selection is False
    assert pre_res.shap_explanations is None

    # Post-selection generates SHAP + preserves invariants and JSON round-trips cleanly.
    post_res = ctrl.explain_post_selection(
        run_id="run_m4",
        selected_candidate_id="cand_1",
        selection_record_id="sel_m4",
        correlation_id="corr_m4",
        dataset_reference=ds,
        pipeline_config_hash="b" * 64,
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        primary_metric="f1",
        numerical_columns=("x1", "x2"),
        fitted_pipeline=pipe,
        X_dev_train=X,
        X_val=X,
        y_val=y,
    )
    assert post_res.stage == AssessmentStage.POST_SELECTION
    assert post_res.selection_record_id == "sel_m4"
    assert post_res.can_select_candidate is False
    assert post_res.reopens_selection is False
    assert post_res.shap_explanations is not None
    assert post_res.shap_explanations.applicable is True

    roundtrip = deserialize_contract_json(
        ReliabilityAssessmentResult,
        serialize_contract_json(post_res),
        expected_schema_name="m4.reliability_result",
    )
    assert roundtrip.assessment_id == post_res.assessment_id
