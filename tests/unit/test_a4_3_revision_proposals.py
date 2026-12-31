"""Tests for A4.3 — Targeted Revision Proposal Generation (XIV-62)."""

from __future__ import annotations

import pytest

from agentic_automl.agents import (
    ExperimentOutcomeInput,
    ExperimentPlanner,
    PlanGenerationRequest,
    PlanningContext,
    RevisionDecisionType,
    RevisionProposalGenerator,
    RevisionRoutingPath,
)
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.privacy import PrivacyController
from agentic_automl.sandbox import ExecutionOutcomeStatus
from agentic_automl.training import TrainingJobStatus


def _prep(isolated_workspace, synthetic_classification_csv):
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
        request_id="req_a43_001",
        version_record=ver,
        objective_original="Predict churn",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, profile)
    priv = PrivacyController(isolated_workspace, dm).assess_and_sanitize(
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        profile=profile,
    )
    ctx = PlanningContext(
        user_request=req,
        dataset_profile=profile,
        task_assessment=task,
        privacy_assessment=priv,
    )
    handoff = ExperimentPlanner().generate_plans(
        ctx,
        PlanGenerationRequest(
            run_id="run_a43_001",
            request_id="req_a43_001",
            correlation_id="corr_a43_001",
            authorized_allowance=3,
            a1_approval_id="a1_app_001",
        ),
    )
    return ctx, handoff.valid_plans


@pytest.mark.unit
def test_targeted_refine_preserves_unaffected_components_and_replace_routes_to_a2_a3(
    isolated_workspace, synthetic_classification_csv
) -> None:
    ctx, plans = _prep(isolated_workspace, synthetic_classification_csv)
    rf_plan = next(p for p in plans if p.model.estimator.component_id == "clf_random_forest")
    gen = RevisionProposalGenerator()

    # Overfitting -> Path A targeted REFINE keeping estimator_id and preprocessing intact.
    overfit_outcome = ExperimentOutcomeInput(
        run_id="run_a43_001",
        correlation_id="corr_a43_001",
        candidate_id="cand_rf_01",
        plan_id=rf_plan.plan_id,
        training_status=TrainingJobStatus.SUCCEEDED,
        sandbox_status=ExecutionOutcomeStatus.SUCCEEDED,
        estimator_id=rf_plan.model.estimator.component_id,
        primary_metric_name="f1",
        primary_score=0.70,
        train_primary_score=0.98,
        overfit_gap=0.28,
        overfit_warning=True,
    )
    prop_refine = gen.propose_revision(
        outcome=overfit_outcome,
        current_plan=rf_plan,
        dataset_profile=ctx.dataset_profile,
        task_assessment=ctx.task_assessment,
        privacy_assessment=ctx.privacy_assessment,
        revision_number=1,
    )
    assert prop_refine.decision == RevisionDecisionType.REFINE
    assert prop_refine.routing_path == RevisionRoutingPath.PATH_A_TARGETED_ADJUSTMENT
    assert prop_refine.revised_plan is not None
    assert prop_refine.revised_plan.parent_plan_id == rf_plan.plan_id
    assert prop_refine.revised_plan.plan_version == rf_plan.plan_version + 1
    assert prop_refine.revised_plan.model.estimator.component_id == "clf_random_forest"
    assert prop_refine.revised_plan.preprocessing == rf_plan.preprocessing
    assert "max_depth" in prop_refine.revised_plan.model.estimator.params
    assert prop_refine.estimate_is_unmeasured is True

    # Poor performance -> Path B REPLACE without bypassing A2/A3.
    poor_outcome = ExperimentOutcomeInput(
        run_id="run_a43_001",
        correlation_id="corr_a43_001",
        candidate_id="cand_rf_01",
        plan_id=rf_plan.plan_id,
        training_status=TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE,
        sandbox_status=ExecutionOutcomeStatus.SUCCEEDED,
        estimator_id=rf_plan.model.estimator.component_id,
        primary_metric_name="f1",
        primary_score=0.31,
        poor_performance=True,
    )
    prop_replace = gen.propose_revision(
        outcome=poor_outcome,
        current_plan=rf_plan,
        dataset_profile=ctx.dataset_profile,
        task_assessment=ctx.task_assessment,
        privacy_assessment=ctx.privacy_assessment,
        revision_number=1,
    )
    assert prop_replace.decision == RevisionDecisionType.REPLACE
    assert prop_replace.routing_path == RevisionRoutingPath.PATH_B_NEW_STRATEGY
    assert prop_replace.revised_plan is None
    assert prop_replace.replacement_guidance is not None
    assert "clf_random_forest" in prop_replace.replacement_guidance.constraints.forbidden_estimators
