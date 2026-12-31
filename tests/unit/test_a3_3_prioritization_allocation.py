"""Tests for A3.3 — Candidate Prioritisation & Equal-Then-Adjust Allocation (XIV-58)."""

from __future__ import annotations

import pytest

from agentic_automl.agents import (
    AgentError,
    AgentErrorCode,
    CandidatePrioritizerAndAllocator,
    ObservedCandidateEvidence,
)
from agentic_automl.agents.plan_schemas import (
    ExperimentPlan,
    PlanEvaluationStrategy,
    PlanFeatureStrategy,
    PlanModelStrategy,
    PlanPreprocessingStrategy,
    PlanProvenance,
    PlanTuningIntent,
)
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.pipelines import ColumnGroupSpec, EstimatorSpec, PipelineTaskType, StepSpec
from agentic_automl.training import MetricDirection


def _setup(isolated_workspace, synthetic_classification_csv):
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
        request_id="req_a33_001",
        version_record=ver,
        objective_original="Predict churn",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, profile)
    return profile, task


def _plan(profile, task, plan_id: str, est_id: str, family: str) -> ExperimentPlan:
    return ExperimentPlan(
        plan_id=plan_id,
        run_id="run_a33_001",
        request_id="req_a33_001",
        correlation_id="corr_a33_001",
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
            numerical_steps=(StepSpec(component_id="num_imputer_median"),),
            categorical_steps=(
                StepSpec(component_id="cat_imputer_most_frequent"),
                StepSpec(component_id="encoder_onehot", params={"sparse_output": False}),
            ),
            rationale="Prep",
        ),
        feature_processing=PlanFeatureStrategy(rationale="Features"),
        model=PlanModelStrategy(
            model_family=family,
            estimator=EstimatorSpec(component_id=est_id),
            rationale="Model",
        ),
        tuning=PlanTuningIntent(rationale="Tune"),
        evaluation=PlanEvaluationStrategy(
            primary_metric="f1",
            direction=MetricDirection.MAXIMIZE,
            metric_rationale="F1 score",
        ),
        assumptions=("Tabular",),
        rationale="Plan",
        provenance=PlanProvenance(
            profile_id=profile.profile_id,
            assessment_id=task.assessment_id,
            privacy_decision_id="priv_001",
            registry_version="p1-1.0",
        ),
    )


@pytest.mark.unit
def test_equal_then_adjust_initial_equal_and_evidence_reallocation(
    isolated_workspace, synthetic_classification_csv
) -> None:
    profile, task = _setup(isolated_workspace, synthetic_classification_csv)
    allocator = CandidatePrioritizerAndAllocator()
    plans = [
        _plan(profile, task, "plan_01", "clf_logistic_regression", "linear"),
        _plan(profile, task, "plan_02", "clf_random_forest", "bagging_ensemble"),
        _plan(profile, task, "plan_03", "clf_svc", "kernel_svm"),
    ]
    ranked, scores = allocator.prioritize(
        plans,
        dataset_profile=profile,
        task_assessment=task,
        advisory_llm_hints={"plan_03": 100.0},  # Bounded, cannot override rules
    )
    assert len(scores) == 3
    assert all(-0.05 <= s.llm_advisory_delta <= 0.05 for s in scores)

    allocs = allocator.allocate_initial_equal(
        ranked,
        candidate_ids=("cand_01", "cand_02", "cand_03"),
        available_timeout_seconds=120.0,
        available_trials=10,
    )
    assert all(a.allocation_phase == "equal_initial" for a in allocs)
    assert [a.max_trials for a in allocs] == [4, 3, 3]
    assert sum(a.max_trials for a in allocs) == 10
    assert all(a.timeout_seconds == 40.0 for a in allocs)

    # Reallocation without valid evidence is rejected.
    with pytest.raises(AgentError) as invalid_ev:
        allocator.adjust_allocations_from_evidence(
            allocs,
            observed_evidence=[
                ObservedCandidateEvidence(
                    candidate_id="cand_01",
                    valid_evidence=False,
                    observed_cost_seconds=1.0,
                    observed_progress=0.1,
                )
            ],
            remaining_timeout_seconds=90.0,
            remaining_trials=6,
        )
    assert invalid_ev.value.error_info.code == AgentErrorCode.INVALID_INPUT.value

    adjusted = allocator.adjust_allocations_from_evidence(
        allocs,
        observed_evidence=[
            ObservedCandidateEvidence(
                candidate_id="cand_01",
                valid_evidence=True,
                observed_cost_seconds=5.0,
                observed_progress=0.9,
                feasible=True,
            ),
            ObservedCandidateEvidence(
                candidate_id="cand_03",
                valid_evidence=True,
                observed_cost_seconds=35.0,
                observed_progress=0.1,
                feasible=False,
            ),
        ],
        remaining_timeout_seconds=90.0,
        remaining_trials=6,
    )
    assert all(a.allocation_phase == "adjusted" for a in adjusted)
    assert sum(a.max_trials for a in adjusted) <= 6
    assert adjusted[0].timeout_seconds > adjusted[2].timeout_seconds
