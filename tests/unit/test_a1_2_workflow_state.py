"""Tests for A1.2 — Authoritative Workflow State & Lifecycle Management (XIV-49)."""

from __future__ import annotations

import pytest

from agentic_automl.agents import (
    AgentError,
    AgentErrorCode,
    CandidateState,
    RunState,
    WorkflowStateService,
)
from agentic_automl.contracts import ContextUpdateProposal, verify_snapshot_lineage
from agentic_automl.data import RunLivenessState


@pytest.mark.unit
def test_legal_transitions_f3_lineage_and_liveness(isolated_workspace) -> None:
    svc = WorkflowStateService(workspace=isolated_workspace)
    snap0 = svc.create_run(
        run_id="run_a12_001",
        correlation_id="corr_a12_001",
        request_id="req_a12_001",
    )
    assert snap0.sequence_number == 0
    assert svc.get_run_liveness("run_a12_001") == RunLivenessState.ACTIVE
    assert svc.get_run_liveness("run_missing_999") == RunLivenessState.MISSING

    proposal = ContextUpdateProposal(
        source_snapshot_id=snap0.snapshot_id,
        producer="A1",
        active_plan_id="plan_001",
    )
    st1, ver1, snap1 = svc.transition_run(
        "run_a12_001",
        to_state=RunState.PLANNING,
        expected_version=0,
        idempotency_key="tr_plan",
        reason="Start planning",
        proposal=proposal,
    )
    assert st1 == RunState.PLANNING
    assert ver1 == 1
    assert snap1.context.active_plan_id == "plan_001"

    st2, ver2, _ = svc.transition_run(
        "run_a12_001",
        to_state=RunState.EXECUTING_CANDIDATES,
        expected_version=1,
        idempotency_key="tr_exec",
        reason="Execute candidates",
    )
    assert st2 == RunState.EXECUTING_CANDIDATES
    assert ver2 == 2

    st3, ver3, _ = svc.transition_run(
        "run_a12_001",
        to_state=RunState.COMPLETED,
        expected_version=2,
        idempotency_key="tr_done",
        reason="Completed cleanly",
    )
    assert st3 == RunState.COMPLETED
    assert ver3 == 3
    assert svc.get_run_liveness("run_a12_001") == RunLivenessState.COMPLETED

    verify_snapshot_lineage(svc.get_snapshot_lineage("run_a12_001"))
    assert (isolated_workspace.root / "runs" / "run_a12_001" / "state.json").is_file()


@pytest.mark.unit
def test_invalid_transition_stale_version_unauthorized_and_idempotency() -> None:
    svc = WorkflowStateService()
    svc.create_run(
        run_id="run_a12_002",
        correlation_id="corr_a12_002",
        request_id="req_a12_002",
    )

    with pytest.raises(AgentError) as unauth:
        svc.transition_run(
            "run_a12_002",
            to_state=RunState.PLANNING,
            expected_version=0,
            idempotency_key="unauth",
            reason="Illegal direct agent mutation",
            authorized_by="A2",
        )
    assert unauth.value.error_info.code == AgentErrorCode.UNAUTHORIZED_MUTATION.value

    with pytest.raises(AgentError) as illegal:
        svc.transition_run(
            "run_a12_002",
            to_state=RunState.COMPLETED,
            expected_version=0,
            idempotency_key="bad_jump",
            reason="Illegal direct jump",
        )
    assert illegal.value.error_info.code == AgentErrorCode.INVALID_STATE_TRANSITION.value

    svc.transition_run(
        "run_a12_002",
        to_state=RunState.PLANNING,
        expected_version=0,
        idempotency_key="key_k1",
        reason="Advance to planning",
    )
    # Duplicate idempotency key does not mutate or fail.
    st_dup, ver_dup, _ = svc.transition_run(
        "run_a12_002",
        to_state=RunState.PLANNING,
        expected_version=0,
        idempotency_key="key_k1",
        reason="Duplicate",
    )
    assert (st_dup, ver_dup) == (RunState.PLANNING, 1)

    with pytest.raises(AgentError) as stale:
        svc.transition_run(
            "run_a12_002",
            to_state=RunState.SELECTING_CANDIDATES,
            expected_version=0,
            idempotency_key="key_k2",
            reason="Stale version",
        )
    assert stale.value.error_info.code == AgentErrorCode.STALE_STATE_VERSION.value


@pytest.mark.unit
def test_candidate_isolation_preserves_succeeded_when_sibling_fails() -> None:
    svc = WorkflowStateService()
    svc.create_run(
        run_id="run_a12_003",
        correlation_id="corr_a12_003",
        request_id="req_a12_003",
    )
    c1 = svc.register_candidate("run_a12_003", candidate_id="cand_001", plan_id="plan_001")
    c2 = svc.register_candidate("run_a12_003", candidate_id="cand_002", plan_id="plan_002")

    c1 = svc.transition_candidate(
        "run_a12_003",
        candidate_id="cand_001",
        to_state=CandidateState.RUNNING,
        expected_version=c1.version,
        idempotency_key="c1_run",
        reason="Start c1",
    )
    c1 = svc.transition_candidate(
        "run_a12_003",
        candidate_id="cand_001",
        to_state=CandidateState.SUCCEEDED,
        expected_version=c1.version,
        idempotency_key="c1_ok",
        reason="c1 succeeded",
        primary_score=0.91,
    )

    c2 = svc.transition_candidate(
        "run_a12_003",
        candidate_id="cand_002",
        to_state=CandidateState.RUNNING,
        expected_version=c2.version,
        idempotency_key="c2_run",
        reason="Start c2",
    )
    c2 = svc.transition_candidate(
        "run_a12_003",
        candidate_id="cand_002",
        to_state=CandidateState.RUNTIME_FAILED,
        expected_version=c2.version,
        idempotency_key="c2_fail",
        reason="c2 failed",
    )

    succeeded = svc.get_succeeded_candidates("run_a12_003")
    assert [c.candidate_id for c in succeeded] == ["cand_001"]
    assert c2.state == CandidateState.RUNTIME_FAILED
    assert len(svc.get_events("run_a12_003")) == 4
