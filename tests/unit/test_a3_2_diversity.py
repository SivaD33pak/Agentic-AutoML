"""Tests for A3.2 — Plan Diversity & Redundancy Detection (XIV-57)."""

from __future__ import annotations

import pytest

from agentic_automl.agents import (
    AgentSettings,
    ExperimentPlan,
    PlanDiversityAnalyzer,
    PlanEvaluationStrategy,
    PlanFeatureStrategy,
    PlanModelStrategy,
    PlanPreprocessingStrategy,
    PlanProvenance,
    PlanTuningIntent,
    TuningIntensity,
)
from agentic_automl.contracts import DatasetReference
from agentic_automl.pipelines import (
    ColumnGroupSpec,
    EstimatorSpec,
    PipelineTaskType,
    StepSpec,
)
from agentic_automl.training import MetricDirection


def _plan(
    plan_id: str,
    *,
    family: str = "bagging_ensemble",
    est_id: str = "clf_random_forest",
    num_steps: tuple[StepSpec, ...] = (StepSpec(component_id="num_imputer_median"),),
    fs: StepSpec | None = None,
    tuning_intensity: TuningIntensity = TuningIntensity.LIGHT,
    metric: str = "f1",
) -> ExperimentPlan:
    return ExperimentPlan(
        plan_id=plan_id,
        run_id="run_a32_001",
        request_id="req_a32_001",
        correlation_id="corr_a32_001",
        objective_reference="Predict churn",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        dataset_reference=DatasetReference(
            dataset_id="ds_1",
            dataset_version="v1",
            fingerprint_sha256="a" * 64,
        ),
        target_column="churn",
        columns=ColumnGroupSpec(numerical_columns=("x1", "x2")),
        preprocessing=PlanPreprocessingStrategy(
            enabled=bool(num_steps),
            numerical_steps=num_steps,
            rationale="Prep",
        ),
        feature_processing=PlanFeatureStrategy(
            feature_selection=fs,
            rationale="Features",
        ),
        model=PlanModelStrategy(
            model_family=family,
            estimator=EstimatorSpec(component_id=est_id, params={}),
            rationale="Model",
        ),
        tuning=PlanTuningIntent(
            enabled=tuning_intensity != TuningIntensity.NONE,
            intensity=tuning_intensity,
            suggested_max_trials=5,
            rationale="Tune",
        ),
        evaluation=PlanEvaluationStrategy(
            primary_metric=metric,
            direction=MetricDirection.MAXIMIZE,
            metric_rationale="Metric",
        ),
        assumptions=("Tabular data",),
        rationale="Diversity test plan",
        provenance=PlanProvenance(
            profile_id="prof_001",
            assessment_id="task_001",
            privacy_decision_id="priv_001",
            registry_version="p1-1.0",
        ),
    )


@pytest.mark.unit
def test_exact_near_duplicate_detection_and_same_family_preservation() -> None:
    analyzer = PlanDiversityAnalyzer(AgentSettings(a3_near_duplicate_threshold=0.85))
    p_base = _plan("plan_01")
    p_exact = _plan("plan_02")  # Exact structural duplicate of plan_01
    p_near = _plan(
        "plan_03", tuning_intensity=TuningIntensity.MODERATE
    )  # Near duplicate (0.925 >= 0.85)
    # Same family & estimator, but meaningful differences in preprocessing, FS & tuning!
    p_meaningful = _plan(
        "plan_04",
        family="bagging_ensemble",
        est_id="clf_extra_trees",
        num_steps=(
            StepSpec(component_id="num_imputer_mean"),
            StepSpec(component_id="scaler_robust"),
        ),
        fs=StepSpec(component_id="selector_variance_threshold"),
        tuning_intensity=TuningIntensity.NONE,
    )
    p_linear = _plan(
        "plan_05",
        family="linear",
        est_id="clf_logistic_regression",
        num_steps=(
            StepSpec(component_id="num_imputer_median"),
            StepSpec(component_id="scaler_standard"),
        ),
    )

    retained, assessment, rejections = analyzer.deduplicate(
        [p_base, p_exact, p_near, p_meaningful, p_linear]
    )
    retained_ids = [p.plan_id for p in retained]
    assert "plan_01" in retained_ids
    assert "plan_04" in retained_ids  # Preserved despite same model_family!
    assert "plan_05" in retained_ids
    assert "plan_02" not in retained_ids
    assert "plan_03" not in retained_ids
    assert len(rejections) == 2
    assert assessment.removed_duplicates[0].is_exact_duplicate is True
    assert assessment.removed_duplicates[1].is_near_duplicate is True
