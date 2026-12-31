"""Tests for S1.2 — Authoritative Run Status & Progress Updates (XIV-133)."""

from __future__ import annotations

from datetime import timedelta

import pytest

from agentic_automl.agents import RunState
from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import utc_now
from agentic_automl.ui import (
    RunEventView,
    RunProgressTracker,
    RunStatusView,
    WorkspaceBackendService,
)


@pytest.mark.unit
def test_s1_2_authoritative_states_missing_progress_and_tracker_isolation(
    isolated_workspace: ManagedWorkspace,
) -> None:
    backend = WorkspaceBackendService(isolated_workspace)
    try:
        state_svc = backend.orchestrator.state_service
        state_svc.create_run(
            run_id="run_s12_a",
            correlation_id="corr_s12_a",
            request_id="req_s12_a",
        )
        # Initial state has zero events -> progress explicitly marked unavailable
        tracker = RunProgressTracker()
        v0 = backend.get_run_status("run_s12_a", tracker=tracker)
        assert v0.state == RunState.INITIALIZED.value
        assert v0.state_version == 0
        assert v0.progress_available is False
        assert "unavailable" in v0.progress_message.lower()

        # Transition to PLANNING -> version 1 with event
        state_svc.transition_run(
            "run_s12_a",
            to_state=RunState.PLANNING,
            expected_version=0,
            idempotency_key="k_plan_a",
            reason="Entering planning",
        )
        v1 = backend.get_run_status("run_s12_a", tracker=tracker)
        assert v1.state == RunState.PLANNING.value
        assert v1.state_version == 1
        assert v1.progress_available is True
        assert len(v1.events) == 1

        # Stale/out-of-order status (version=0) must NOT regress tracker
        stale = v0.model_copy(update={"state": RunState.INITIALIZED.value, "state_version": 0})
        applied_stale = tracker.apply(stale)
        assert applied_stale.state_version == 1
        assert applied_stale.state == RunState.PLANNING.value

        # Duplicate event timestamps/types are deduplicated
        t_now = utc_now()
        dup_ev = RunEventView(
            event_type="a1.run.planning",
            category="workflow",
            producer="A1",
            occurred_at=t_now,
            summary="PLANNING",
        )
        view_dup = RunStatusView(
            run_id="run_s12_a",
            state=RunState.EXECUTING_CANDIDATES.value,
            state_version=2,
            is_terminal=False,
            progress_available=True,
            progress_message="Running",
            current_stage=RunState.EXECUTING_CANDIDATES.value,
            events=(dup_ev, dup_ev),
        )
        deduped = tracker.apply(view_dup)
        assert len(deduped.events) == 1

        # Run B remains strictly isolated from Run A
        view_b = RunStatusView(
            run_id="run_s12_b",
            state=RunState.FAILED.value,
            state_version=1,
            is_terminal=True,
            progress_available=True,
            progress_message="Failed",
            current_stage=RunState.FAILED.value,
            events=(
                RunEventView(
                    event_type="a1.run.failed",
                    category="error",
                    producer="A1",
                    occurred_at=t_now + timedelta(seconds=1),
                    summary="FAILED",
                ),
            ),
        )
        out_b = tracker.apply(view_b)
        assert out_b.run_id == "run_s12_b"
        assert tracker.apply(v1).run_id == "run_s12_a"
        assert tracker.apply(v1).state_version == 2  # v1 is stale relative to v2 on run_s12_a

        # Unknown / missing run returns clean unavailable state without crashing
        missing = backend.get_run_status("run_does_not_exist")
        assert missing.state == "NOT_FOUND"
        assert missing.progress_available is False

        # Temporary backend/repo interruption reports service_available=False cleanly
        backend.experiment_repository.close()
        interrupted = backend.get_run_status("run_only_in_closed_repo")
        assert interrupted.service_available is False
        assert interrupted.state == "UNAVAILABLE"
    finally:
        backend.close()
