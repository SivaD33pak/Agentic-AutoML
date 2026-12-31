"""Tests for S1.3 — Cancellation Requests & Privacy-Safe Error Views (XIV-134)."""

from __future__ import annotations

import pytest

from agentic_automl.agents import RunState
from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import ErrorCategory, ErrorInfo
from agentic_automl.ui import (
    CancellationRequestStatus,
    WorkspaceBackendService,
    build_safe_error_view,
    sanitize_ui_text,
)


@pytest.mark.unit
def test_s1_3_cancellation_distinction_idempotency_and_terminal_rejection(
    isolated_workspace: ManagedWorkspace,
) -> None:
    backend = WorkspaceBackendService(isolated_workspace)
    try:
        state_svc = backend.orchestrator.state_service

        # 1. Unknown run rejected cleanly
        res_missing = backend.request_cancellation("run_unknown_001")
        assert res_missing.status == CancellationRequestStatus.REJECTED_NOT_FOUND

        # 2. Active run -> ACCEPTED_PENDING (not claimed CANCELLED until A1 confirms)
        state_svc.create_run(
            run_id="run_s13_active",
            correlation_id="corr_s13_active",
            request_id="req_s13_active",
        )
        state_svc.transition_run(
            "run_s13_active",
            to_state=RunState.PLANNING,
            expected_version=0,
            idempotency_key="plan_01",
            reason="planning",
        )
        res1 = backend.request_cancellation("run_s13_active", reason="Stop now")
        assert res1.status == CancellationRequestStatus.ACCEPTED_PENDING
        assert res1.authoritative_run_state == RunState.CANCELLING.value
        assert res1.idempotent_repeat is False

        # Repeat cancellation request is safe & idempotent
        res2 = backend.request_cancellation("run_s13_active", reason="Stop again")
        assert res2.status == CancellationRequestStatus.ACCEPTED_PENDING
        assert res2.idempotent_repeat is True

        # Only after A1 confirms CANCELLED does UI report CONFIRMED_CANCELLED
        _, ver = state_svc.get_run_state("run_s13_active")
        state_svc.transition_run(
            "run_s13_active",
            to_state=RunState.CANCELLED,
            expected_version=ver,
            idempotency_key="cancel_01",
            reason="A1 confirmed cancel",
        )
        res3 = backend.request_cancellation("run_s13_active")
        assert res3.status == CancellationRequestStatus.CONFIRMED_CANCELLED
        assert res3.authoritative_run_state == RunState.CANCELLED.value

        # 3. Completed terminal run rejects cancellation
        state_svc.create_run(
            run_id="run_s13_done",
            correlation_id="corr_s13_done",
            request_id="req_s13_done",
        )
        state_svc.transition_run(
            "run_s13_done",
            to_state=RunState.PLANNING,
            expected_version=0,
            idempotency_key="done_01",
            reason="planning",
        )
        state_svc.transition_run(
            "run_s13_done",
            to_state=RunState.EXECUTING_CANDIDATES,
            expected_version=1,
            idempotency_key="done_02",
            reason="exec",
        )
        state_svc.transition_run(
            "run_s13_done",
            to_state=RunState.COMPLETED,
            expected_version=2,
            idempotency_key="done_03",
            reason="done",
        )
        res_term = backend.request_cancellation("run_s13_done")
        assert res_term.status == CancellationRequestStatus.REJECTED_ALREADY_TERMINAL
    finally:
        backend.close()


@pytest.mark.unit
def test_s1_3_error_redaction_strips_paths_secrets_tracebacks_and_pii() -> None:
    raw = (
        "Traceback (most recent call last):\n"
        '  File "C:\\Users\\Alice\\secret_proj\\app.py", line 42, in run\n'
        "RuntimeError: failed with Bearer tok_secret123 for alice@example.com "
        "and api_key=sk-1234567890abcd on /home/alice/data.csv"
    )
    cleaned = sanitize_ui_text(raw)
    assert "Alice" not in cleaned
    assert "C:\\Users" not in cleaned
    assert "/home/alice" not in cleaned
    assert "tok_secret123" not in cleaned
    assert "sk-1234567890abcd" not in cleaned
    assert "alice@example.com" not in cleaned
    assert "Traceback" not in cleaned

    err_info = ErrorInfo(
        code="P4.SANDBOX_FAILED",
        category=ErrorCategory.PROVIDER,
        message="Docker failed at D:\\workspace\\secret\\run_1 with password=supersecret",
        retryable=True,
        producer="P4",
    )
    vm = build_safe_error_view(err_info)
    assert vm is not None
    assert "D:\\workspace" not in vm.message
    assert "supersecret" not in vm.message
    assert "Ollama or Docker" in vm.recovery_guidance
    assert vm.retryable is True
