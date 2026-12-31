"""Tests for A2.2 — Typed Experiment Plan Schema & Provenance (XIV-53)."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from agentic_automl.agents import (
    AgentError,
    AgentErrorCode,
    ExperienceAdvisoryRef,
    ExperimentPlan,
    PlanEvaluationStrategy,
    PlanFeatureStrategy,
    PlanModelStrategy,
    PlanPreprocessingStrategy,
    PlanProvenance,
    PlanTuningIntent,
    TuningIntensity,
    parse_experiment_plan_json,
)
from agentic_automl.contracts import DatasetReference
from agentic_automl.pipelines import (
    ColumnGroupSpec,
    EstimatorSpec,
    PipelineTaskType,
    StepSpec,
)
from agentic_automl.training import MetricDirection


def _build_valid_plan() -> ExperimentPlan:
    return ExperimentPlan(
        plan_id="plan_a22_001",
        run_id="run_a22_001",
        task_id="task_a22_001",
        request_id="req_a22_001",
        correlation_id="corr_a22_001",
        objective_reference="Predict customer churn",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        dataset_reference=DatasetReference(
            dataset_id="ds_churn",
            dataset_version="v1",
            fingerprint_sha256="a" * 64,
            row_count=20,
            column_count=5,
        ),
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
            categorical_steps=(
                StepSpec(component_id="cat_imputer_most_frequent"),
                StepSpec(component_id="encoder_onehot", params={"sparse_output": False}),
            ),
            rationale="Impute and scale numeric features; one-hot encode categoricals.",
        ),
        feature_processing=PlanFeatureStrategy(
            feature_selection=None,
            rationale="Keep full feature set.",
        ),
        model=PlanModelStrategy(
            model_family="linear",
            estimator=EstimatorSpec(
                component_id="clf_logistic_regression", params={"max_iter": 1000}
            ),
            rationale="Interpretable linear baseline.",
        ),
        tuning=PlanTuningIntent(
            enabled=True,
            intensity=TuningIntensity.LIGHT,
            suggested_max_trials=5,
            sampler="tpe",
            rationale="Tune regularization C lightly.",
        ),
        evaluation=PlanEvaluationStrategy(
            primary_metric="f1",
            direction=MetricDirection.MAXIMIZE,
            validation_protocol="stratified_kfold",
            cv_folds=5,
            metric_rationale="F1 balances precision and recall.",
        ),
        assumptions=("No temporal ordering leak.",),
        rationale="Grounded linear baseline for binary churn.",
        provenance=PlanProvenance(
            profile_id="prof_001",
            assessment_id="task_001",
            privacy_decision_id="priv_001",
            registry_version="p1-1.0",
            experience_refs=(
                ExperienceAdvisoryRef(
                    source_experiment_id="exp_001",
                    similarity_score=0.9,
                    note="Advisory note",
                ),
            ),
        ),
    )


@pytest.mark.unit
def test_experiment_plan_json_roundtrip_and_p1_conversion() -> None:
    plan = _build_valid_plan()
    raw = plan.model_dump_json()
    restored = parse_experiment_plan_json(raw)
    assert restored.plan_id == plan.plan_id
    assert restored.provenance.profile_id == "prof_001"
    assert restored.metadata.schema_name == "a2.experiment_plan"

    spec = restored.to_pipeline_specification(candidate_id="cand_a22_001")
    assert spec.estimator.component_id == "clf_logistic_regression"
    assert spec.target_column == "churn"


@pytest.mark.unit
def test_unsupported_plan_version_and_executable_code_rejection() -> None:
    plan = _build_valid_plan()
    bad_ver_dict = json.loads(plan.model_dump_json())
    bad_ver_dict["schema_version"] = "99.0"
    with pytest.raises(AgentError) as exc:
        parse_experiment_plan_json(json.dumps(bad_ver_dict))
    assert exc.value.error_info.code == AgentErrorCode.UNSUPPORTED_PLAN_VERSION.value

    with pytest.raises(ValidationError):
        plan.model_copy(update={"rationale": "exec('import os')"})
        ExperimentPlan.model_validate(
            {**json.loads(plan.model_dump_json()), "rationale": "exec('import os')"}
        )
