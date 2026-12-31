"""Tests for A1.3 — Cancellation, Deadlines & Bounded Recovery (XIV-50)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from agentic_automl.agents import (
    AgentError,
    AgentErrorCode,
    CancellationCoordinator,
    CancellationPhase,
    CandidateState,
    DeadlineManager,
    RetryPolicyCoordinator,
    RunState,
    WorkflowStateService,
)
from agentic_automl.contracts import ErrorCategory, ErrorInfo


class _FakeOwner:
    def __init__(self, name: str, *, ack: bool = True, cleanup_ok: bool = True) -> None:
        self.owner_name = name
        self._ack = ack
        self._cleanup_ok = cleanup_ok
        self.signalled = False
        self.cleaned = False

    def signal_cancel(self, run_id: str) -> bool:
        self.signalled = True
        return self._ack

    def cleanup_after_cancel(
        self, run_id: str, *, timeout_seconds: float
    ) -> tuple[bool, str | None]:
        self.cleaned = True
        return (True, None) if self._cleanup_ok else (False, "container_rm_failed")


@pytest.mark.unit
def test_deadline_propagation_caps_child_and_service_timeouts() -> None:
    now = datetime(2026, 12, 31, 12, 0, 0, tzinfo=UTC)
    dl = DeadlineManager(run_timeout_seconds=30.0, started_at=now)

    task_dl = dl.task_deadline(120.0, now=now + timedelta(seconds=10))
    assert (task_dl - (now + timedelta(seconds=10))).total_seconds() == pytest.approx(20.0)

    svc_to = dl.service_timeout_seconds(
        task_deadline_at=task_dl,
        requested_service_seconds=60.0,
        now=now + timedelta(seconds=25),
    )
    assert svc_to == pytest.approx(5.0)

    with pytest.raises(AgentError) as exc:
        dl.task_deadline(10.0, now=now + timedelta(seconds=31))
    assert exc.value.error_info.code == AgentErrorCode.DEADLINE_EXCEEDED.value


@pytest.mark.unit
def test_cooperative_cancellation_preserves_succeeded_and_reports_cleanup() -> None:
    svc = WorkflowStateService()
    svc.create_run(
        run_id="run_a13_001",
        correlation_id="corr_a13_001",
        request_id="req_a13_001",
    )
    c1 = svc.register_candidate("run_a13_001", candidate_id="cand_done", plan_id="plan_001")
    c1 = svc.transition_candidate(
        "run_a13_001",
        candidate_id="cand_done",
        to_state=CandidateState.RUNNING,
        expected_version=c1.version,
        idempotency_key="c1_r",
        reason="run",
    )
    svc.transition_candidate(
        "run_a13_001",
        candidate_id="cand_done",
        to_state=CandidateState.SUCCEEDED,
        expected_version=c1.version,
        idempotency_key="c1_s",
        reason="done",
    )
    svc.register_candidate("run_a13_001", candidate_id="cand_pending", plan_id="plan_002")

    coord = CancellationCoordinator()
    p4_owner = _FakeOwner("P4.sandbox", ack=True, cleanup_ok=True)
    coord.register_owner("run_a13_001", p4_owner)
    rec = coord.request_and_coordinate(
        run_id="run_a13_001",
        state_service=svc,
        reason="User cancelled",
    )
    assert p4_owner.signalled and p4_owner.cleaned
    assert rec.phase == CancellationPhase.COMPLETED
    assert rec.preserved_candidate_ids == ("cand_done",)
    assert svc.get_succeeded_candidates("run_a13_001")[0].candidate_id == "cand_done"

    # Unresponsive / failing cleanup must be explicitly observable.
    coord2 = CancellationCoordinator()
    bad_owner = _FakeOwner("P4.sandbox", ack=False, cleanup_ok=False)
    coord2.register_owner("run_a13_001", bad_owner)
    rec2 = coord2.request_and_coordinate(run_id="run_a13_001", state_service=svc)
    assert rec2.phase == CancellationPhase.CLEANUP_FAILED
    assert rec2.cleanup_errors


@pytest.mark.unit
def test_retry_matrix_and_interrupted_run_recovery() -> None:
    retry_coord = RetryPolicyCoordinator()

    seen_task_ids: list[str] = []

    def _flaky_provider(task_id: str, attempt: int):
        seen_task_ids.append(task_id)
        if attempt == 0:
            return None, ErrorInfo(
                code="F2.CONNECTION_FAILED",
                category=ErrorCategory.PROVIDER,
                message="Temporary socket reset",
                retryable=True,
            )
        return "ok", None

    res, attempts, err = retry_coord.execute_with_transient_retry(
        task_id="task_llm_001",
        fn=_flaky_provider,
        max_retries=1,
    )
    assert res == "ok"
    assert attempts == 2
    assert err is None
    assert seen_task_ids == ["task_llm_001", "task_llm_001"]

    # Permanent validation errors are never retried.
    perm_calls = 0

    def _perm_fail(task_id: str, attempt: int):
        nonlocal perm_calls
        perm_calls += 1
        return None, ErrorInfo(
            code="P4.VALIDATION_FAILED",
            category=ErrorCategory.VALIDATION,
            message="Bad spec",
            retryable=True,
        )

    _, p_attempts, p_err = retry_coord.execute_with_transient_retry(
        task_id="task_p4_001",
        fn=_perm_fail,
        max_retries=2,
    )
    assert perm_calls == 1
    assert p_attempts == 1
    assert p_err is not None

    # Interrupted recovery preserves SUCCEEDED and closes RUNNING without replay.
    svc = WorkflowStateService()
    svc.create_run(
        run_id="run_rec_001",
        correlation_id="corr_rec_001",
        request_id="req_rec_001",
    )
    svc.transition_run(
        "run_rec_001",
        to_state=RunState.PLANNING,
        expected_version=0,
        idempotency_key="rec_r1",
        reason="plan",
    )
    svc.transition_run(
        "run_rec_001",
        to_state=RunState.EXECUTING_CANDIDATES,
        expected_version=1,
        idempotency_key="rec_r2",
        reason="exec",
    )
    c_ok = svc.register_candidate("run_rec_001", candidate_id="cand_ok", plan_id="plan_001")
    c_ok = svc.transition_candidate(
        "run_rec_001",
        candidate_id="cand_ok",
        to_state=CandidateState.RUNNING,
        expected_version=c_ok.version,
        idempotency_key="ok_r",
        reason="run",
    )
    svc.transition_candidate(
        "run_rec_001",
        candidate_id="cand_ok",
        to_state=CandidateState.SUCCEEDED,
        expected_version=c_ok.version,
        idempotency_key="ok_s",
        reason="ok",
    )
    c_mid = svc.register_candidate("run_rec_001", candidate_id="cand_mid", plan_id="plan_002")
    svc.transition_candidate(
        "run_rec_001",
        candidate_id="cand_mid",
        to_state=CandidateState.RUNNING,
        expected_version=c_mid.version,
        idempotency_key="mid_r",
        reason="run",
    )

    final_state, preserved = retry_coord.recover_interrupted_run(
        run_id="run_rec_001",
        state_service=svc,
    )
    assert final_state == RunState.COMPLETED_WITH_WARNINGS
    assert preserved == ("cand_ok",)
