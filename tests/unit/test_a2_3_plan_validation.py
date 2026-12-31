"""Tests for A2.3 — Deterministic Plan Compatibility & Constraint Validation (XIV-54)."""

from __future__ import annotations

import pytest

from agentic_automl.agents import (
    ExperimentPlan,
    PlanConstraints,
    PlanEvaluationStrategy,
    PlanFeatureStrategy,
    PlanModelStrategy,
    PlanPreprocessingStrategy,
    PlanProvenance,
    PlanTuningIntent,
    PlanValidator,
)
from agentic_automl.contracts import BudgetReference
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
    PipelineTaskType,
    StepSpec,
)
from agentic_automl.training import MetricDirection


def _clf_fixtures(isolated_workspace, synthetic_classification_csv):
    dm = DatasetManager(isolated_workspace)
    intake = dm.ingest_local_path(synthetic_classification_csv)
    ver = intake.version_record
    assert ver is not None
    profile = DatasetProfiler().profile_dataset(
        dm,
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        target_column="churn",
    )
    req = build_normalized_request(
        request_id="req_a23_001",
        version_record=ver,
        objective_original="Predict churn",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, profile)
    return profile, task


def _make_plan(
    profile,
    task,
    *,
    est_id="clf_logistic_regression",
    cat_steps=None,
    metric="f1",
    direction=MetricDirection.MAXIMIZE,
    trials=4,
):
    if cat_steps is None:
        cat_steps = (
            StepSpec(component_id="cat_imputer_most_frequent"),
            StepSpec(component_id="encoder_onehot", params={"sparse_output": False}),
        )
    return ExperimentPlan(
        plan_id="plan_a23_001",
        run_id="run_a23_001",
        task_id="task_a23_001",
        request_id="req_a23_001",
        correlation_id="corr_a23_001",
        objective_reference="Predict churn",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        dataset_reference=profile.dataset_reference,
        target_column="churn",
        columns=ColumnGroupSpec(
            numerical_columns=("tenure_months", "monthly_spend"),
            categorical_columns=("plan_tier", "region"),
        ),
        preprocessing=PlanPreprocessingStrategy(
            enabled=True,
            numerical_steps=(
                StepSpec(component_id="num_imputer_median"),
                StepSpec(component_id="scaler_standard"),
            ),
            categorical_steps=cat_steps,
            rationale="Standard preprocessing",
        ),
        feature_processing=PlanFeatureStrategy(
            feature_selection=None,
            rationale="All features",
        ),
        model=PlanModelStrategy(
            model_family="linear",
            estimator=EstimatorSpec(component_id=est_id, params={}),
            rationale="Baseline model",
        ),
        tuning=PlanTuningIntent(
            enabled=True,
            suggested_max_trials=trials,
            rationale="Light tuning",
        ),
        evaluation=PlanEvaluationStrategy(
            primary_metric=metric,
            direction=direction,
            metric_rationale="Metric alignment",
        ),
        assumptions=("Synthetic tabular fixture",),
        rationale="Test plan",
        provenance=PlanProvenance(
            profile_id=profile.profile_id,
            assessment_id=task.assessment_id,
            privacy_decision_id="priv_001",
            registry_version="p1-1.0",
        ),
    )


@pytest.mark.unit
def test_plan_validator_accepts_valid_and_rejects_incompatible_components(
    isolated_workspace, synthetic_classification_csv
) -> None:
    profile, task = _clf_fixtures(isolated_workspace, synthetic_classification_csv)
    validator = PlanValidator()

    valid_plan = _make_plan(profile, task)
    res_ok = validator.validate(valid_plan, dataset_profile=profile, task_assessment=task)
    assert res_ok.valid is True
    assert res_ok.issues == ()

    # Regression estimator on classification task -> deterministic rejection.
    bad_est = _make_plan(profile, task, est_id="reg_ridge")
    res_bad_est = validator.validate(bad_est, dataset_profile=profile, task_assessment=task)
    assert res_bad_est.valid is False
    assert res_bad_est.correctable is True
    assert any(i.rule_code == "A2.ESTIMATOR_TASK_INCOMPATIBLE" for i in res_bad_est.issues)

    # Missing categorical encoder -> deterministic rejection.
    no_enc = _make_plan(profile, task, cat_steps=())
    res_no_enc = validator.validate(no_enc, dataset_profile=profile, task_assessment=task)
    assert res_no_enc.valid is False
    assert any(i.rule_code == "A2.MISSING_CATEGORICAL_ENCODER" for i in res_no_enc.issues)

    # Wrong metric direction + budget exceedance.
    bad_metric = _make_plan(
        profile, task, metric="rmse", direction=MetricDirection.MAXIMIZE, trials=10
    )
    res_metric = validator.validate(
        bad_metric,
        dataset_profile=profile,
        task_assessment=task,
        constraints=PlanConstraints(forbidden_estimators=("clf_logistic_regression",)),
        budget_reference=BudgetReference(budget_id="b_001", max_trials=5),
    )
    codes = {i.rule_code for i in res_metric.issues}
    assert "A2.INCOMPATIBLE_PRIMARY_METRIC" in codes
    assert "A2.ESTIMATOR_FORBIDDEN" in codes
    assert "A2.BUDGET_TRIALS_EXCEEDED" in codes
