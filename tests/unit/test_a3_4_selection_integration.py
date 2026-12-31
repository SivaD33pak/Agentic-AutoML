"""Tests for A3.4 — Candidate Selection Result & A1 Integration (XIV-59)."""

from __future__ import annotations

import pytest

from agentic_automl.agents import (
    AdaptiveCandidatePolicy,
    AdaptiveCandidateSelector,
    AgentSettings,
    ExperimentPlanner,
    PlanGenerationHandoff,
    PlanGenerationRequest,
    PlanningContext,
)
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.privacy import PrivacyController


def _prepare(isolated_workspace, synthetic_classification_csv):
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
        request_id="req_a34_001",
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
    return ctx


@pytest.mark.unit
def test_selection_result_determinism_top_up_and_insufficient_candidates(
    isolated_workspace, synthetic_classification_csv
) -> None:
    ctx = _prepare(isolated_workspace, synthetic_classification_csv)
    planner = ExperimentPlanner()
    handoff = planner.generate_plans(
        ctx,
        PlanGenerationRequest(
            run_id="run_a34_001",
            request_id="req_a34_001",
            correlation_id="corr_a34_001",
            authorized_allowance=3,
            a1_approval_id="a1_app_001",
        ),
    )

    selector = AdaptiveCandidateSelector(settings=AgentSettings())
    res1 = selector.select_candidates(
        run_id="run_a34_001",
        correlation_id="corr_a34_001",
        handoff=handoff,
        dataset_profile=ctx.dataset_profile,
        task_assessment=ctx.task_assessment,
        a1_max_candidates=3,
        remaining_run_seconds=180.0,
        remaining_trials=9,
    )
    res2 = selector.select_candidates(
        run_id="run_a34_001",
        correlation_id="corr_a34_001",
        handoff=handoff,
        dataset_profile=ctx.dataset_profile,
        task_assessment=ctx.task_assessment,
        a1_max_candidates=3,
        remaining_run_seconds=180.0,
        remaining_trials=9,
    )
    assert res1.selected_candidate_ids == res2.selected_candidate_ids
    assert [p.plan_id for p in res1.selected_plans] == [p.plan_id for p in res2.selected_plans]
    assert len(res1.selected_plans) >= 2
    assert sum(a.max_trials for a in res1.allocations) <= 9

    # Single-family input recommends at most one Option A top-up when top_ups_used == 0.
    single_handoff = PlanGenerationHandoff(
        run_id="run_a34_001",
        correlation_id="corr_a34_001",
        request_id="req_a34_001",
        a1_approval_id="a1_app_001",
        authorized_allowance=3,
        valid_plans=(handoff.valid_plans[0],),
    )
    res_single = selector.select_candidates(
        run_id="run_a34_001",
        correlation_id="corr_a34_001",
        handoff=single_handoff,
        dataset_profile=ctx.dataset_profile,
        task_assessment=ctx.task_assessment,
        a1_max_candidates=3,
        remaining_run_seconds=180.0,
        remaining_trials=9,
        top_ups_used=0,
    )
    assert res_single.top_up_recommendation.recommended is True

    res_after_topup = selector.select_candidates(
        run_id="run_a34_001",
        correlation_id="corr_a34_001",
        handoff=single_handoff,
        dataset_profile=ctx.dataset_profile,
        task_assessment=ctx.task_assessment,
        a1_max_candidates=3,
        remaining_run_seconds=180.0,
        remaining_trials=9,
        top_ups_used=1,
    )
    assert res_after_topup.top_up_recommendation.recommended is False

    # Empty valid plans returns safe zero selection.
    empty_handoff = PlanGenerationHandoff(
        run_id="run_a34_001",
        correlation_id="corr_a34_001",
        request_id="req_a34_001",
        a1_approval_id="a1_app_001",
        authorized_allowance=3,
        valid_plans=(),
    )
    res_empty = selector.select_candidates(
        run_id="run_a34_001",
        correlation_id="corr_a34_001",
        handoff=empty_handoff,
        dataset_profile=ctx.dataset_profile,
        task_assessment=ctx.task_assessment,
        a1_max_candidates=3,
        remaining_run_seconds=180.0,
        remaining_trials=9,
    )
    assert res_empty.target_candidate_count == 0
    assert res_empty.selected_plans == ()
    assert isinstance(selector.count_policy, AdaptiveCandidatePolicy)
