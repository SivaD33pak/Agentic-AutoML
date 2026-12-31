"""Tests for A1.4 — Run Budgets, Termination & Replanning Coordination (XIV-51)."""

from __future__ import annotations

import pytest

from agentic_automl.agents import (
    AgentError,
    AgentErrorCode,
    AllowanceProposal,
    CandidateAllocation,
    DeadlineManager,
    RunBudgetManager,
    RunBudgetPolicy,
    RunState,
    TopUpRecommendation,
    resolve_terminal_run_state,
)
from agentic_automl.contracts import ErrorCategory, ErrorInfo


@pytest.mark.unit
def test_budget_ceilings_top_up_limit_and_allocation_guards() -> None:
    policy = RunBudgetPolicy(
        budget_id="budget_test_01",
        run_timeout_seconds=120.0,
        task_timeout_seconds=60.0,
        max_candidates=2,
        max_total_experiments=4,
        max_llm_calls=3,
        max_llm_tokens=5000,
        max_revisions=1,
        max_top_ups=1,
    )
    mgr = RunBudgetManager(policy)
    dl = DeadlineManager(run_timeout_seconds=120.0)

    # A3 proposes 5 plans, A1 clamps to max_candidates=2.
    req = mgr.authorize_a2_allowance(
        proposal=AllowanceProposal(
            policy_version="a3-1.0",
            proposed_allowance=5,
            min_bound=1,
            max_bound=5,
            can_proceed=True,
            reasons=("test",),
        ),
        run_id="run_b01",
        request_id="req_b01",
        correlation_id="corr_b01",
        deadline=dl,
    )
    assert req.authorized_allowance == 2

    # First top-up succeeds; second top-up is rejected.
    mgr.authorize_top_up(
        TopUpRecommendation(recommended=True, additional_allowance=1, reason="Need diversity"),
        run_id="run_b01",
        request_id="req_b01_t1",
        correlation_id="corr_b01",
        deadline=dl,
    )
    with pytest.raises(AgentError) as top_exc:
        mgr.authorize_top_up(
            TopUpRecommendation(recommended=True, additional_allowance=1, reason="Second try"),
            run_id="run_b01",
            request_id="req_b01_t2",
            correlation_id="corr_b01",
            deadline=dl,
        )
    assert top_exc.value.error_info.code == AgentErrorCode.TOP_UP_EXHAUSTED.value

    # Allocations exceeding max_total_experiments are rejected.
    with pytest.raises(AgentError) as alloc_exc:
        mgr.validate_a3_allocations(
            [
                CandidateAllocation(
                    candidate_id="cand_001",
                    plan_id="plan_001",
                    priority_rank=1,
                    timeout_seconds=30.0,
                    max_trials=3,
                    rationale="t1",
                ),
                CandidateAllocation(
                    candidate_id="cand_002",
                    plan_id="plan_002",
                    priority_rank=2,
                    timeout_seconds=30.0,
                    max_trials=3,
                    rationale="t2",
                ),
            ],
            deadline=dl,
        )
    assert alloc_exc.value.error_info.code == AgentErrorCode.BUDGET_EXCEEDED.value

    assert mgr.authorize_a4_revision(run_id="run_b01", correlation_id="corr_b01") == 1
    with pytest.raises(AgentError) as rev_exc:
        mgr.authorize_a4_revision(run_id="run_b01", correlation_id="corr_b01")
    assert rev_exc.value.error_info.code == AgentErrorCode.REPLAN_LIMIT_EXCEEDED.value


@pytest.mark.unit
def test_terminal_run_state_resolution_matrix() -> None:
    err = ErrorInfo(code="A1.RUN_FAILED", category=ErrorCategory.EXECUTION, message="Failed")
    assert (
        resolve_terminal_run_state(
            cancelled=True,
            timed_out=False,
            succeeded_count=1,
            failed_count=0,
            warnings=(),
            fatal_error=None,
        )
        == RunState.CANCELLED
    )
    assert (
        resolve_terminal_run_state(
            cancelled=False,
            timed_out=True,
            succeeded_count=0,
            failed_count=1,
            warnings=(),
            fatal_error=None,
        )
        == RunState.TIMED_OUT
    )
    assert (
        resolve_terminal_run_state(
            cancelled=False,
            timed_out=False,
            succeeded_count=0,
            failed_count=2,
            warnings=(),
            fatal_error=err,
        )
        == RunState.FAILED
    )
    assert (
        resolve_terminal_run_state(
            cancelled=False,
            timed_out=False,
            succeeded_count=1,
            failed_count=1,
            warnings=(),
            fatal_error=None,
        )
        == RunState.COMPLETED_WITH_WARNINGS
    )
    assert (
        resolve_terminal_run_state(
            cancelled=False,
            timed_out=False,
            succeeded_count=2,
            failed_count=0,
            warnings=(),
            fatal_error=None,
        )
        == RunState.COMPLETED
    )
