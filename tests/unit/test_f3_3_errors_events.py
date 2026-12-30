"""Tests for F3.3 — Common ErrorInfo and RunEvent envelopes (XIV-17)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agentic_automl.contracts import (
    ErrorCategory,
    ErrorInfo,
    ErrorSeverity,
    EventCategory,
    RunEvent,
    wrap_error,
)


def test_error_info_constructs_with_domain_qualified_code_and_safe_details() -> None:
    err = ErrorInfo(
        code="P4.VALIDATION_FAILED",
        category=ErrorCategory.VALIDATION,
        severity=ErrorSeverity.ERROR,
        message="Pipeline specification contains disallowed estimator",
        retryable=False,
        details={"estimator": "XGBCustom", "prompt_tokens": 120},
        producer="P4.validator",
        run_id="run_001",
        task_id="task_validate",
        request_id="req_001",
        correlation_id="corr_001",
    )
    assert err.domain == "P4"
    assert err.origin_domain == "P4"
    assert err.origin_code == "P4.VALIDATION_FAILED"
    assert err.retryable is False
    with pytest.raises(TypeError):
        err.details["estimator"] = "other"  # type: ignore[index]


def test_error_info_rejects_invalid_codes_domain_mismatch_and_unsafe_payloads() -> None:
    with pytest.raises(ValidationError, match="domain-qualified"):
        ErrorInfo(
            code="VALIDATION_FAILED",
            category=ErrorCategory.VALIDATION,
            message="Missing domain prefix",
        )

    with pytest.raises(ValidationError, match="must match code prefix"):
        ErrorInfo(
            code="P4.VALIDATION_FAILED",
            domain="M1",
            category=ErrorCategory.VALIDATION,
            message="Mismatched domain",
        )

    with pytest.raises(ValidationError, match="bearer credential"):
        ErrorInfo(
            code="F2.AUTH_ERROR",
            category=ErrorCategory.PROVIDER,
            message="Failed with Bearer secret_token_12345",
        )

    with pytest.raises(ValidationError, match="raw Python traceback"):
        ErrorInfo(
            code="M1.EXEC_FAILED",
            category=ErrorCategory.EXECUTION,
            message="Traceback (most recent call last):\n  File ...",
        )

    with pytest.raises(ValidationError, match="Sensitive metadata key"):
        ErrorInfo(
            code="D4.SANITIZATION_BLOCKED",
            category=ErrorCategory.PRIVACY,
            message="Blocked sensitive field",
            details={"api_key": "sk-1234567890"},
        )


def test_wrap_error_preserves_originating_identity_and_correlation() -> None:
    root = ErrorInfo(
        code="F2.INFERENCE_TIMEOUT",
        category=ErrorCategory.PROVIDER,
        message="Local Ollama inference exceeded deadline",
        retryable=True,
        producer="F2.ollama",
        run_id="run_001",
        task_id="task_plan",
        request_id="req_001",
        correlation_id="corr_001",
    )
    mid = wrap_error(
        root,
        code="A2.PLAN_GENERATION_FAILED",
        message="Planner failed to obtain plan from runtime",
        producer="A2.planner",
        details={"attempt": 1},
    )
    top = wrap_error(
        mid,
        code="A1.TASK_FAILED",
        message="Orchestrator marked planning task failed",
        category=ErrorCategory.EXECUTION,
        producer="A1.orchestrator",
    )

    assert top.code == "A1.TASK_FAILED"
    assert top.domain == "A1"
    assert top.origin_code == "F2.INFERENCE_TIMEOUT"
    assert top.origin_domain == "F2"
    assert top.run_id == "run_001"
    assert top.task_id == "task_plan"
    assert top.request_id == "req_001"
    assert top.correlation_id == "corr_001"
    assert top.cause is not None and top.cause.cause == root

    # Explicitly overriding origin_code to erase cause identity must fail.
    with pytest.raises(ValidationError, match="must preserve cause's originating code"):
        ErrorInfo(
            code="A1.TASK_FAILED",
            category=ErrorCategory.EXECUTION,
            message="Attempted erase",
            origin_code="A1.TASK_FAILED",
            cause=root,
        )


def test_run_event_passes_in_process_and_enforces_correlation_and_safety() -> None:
    err = ErrorInfo(
        code="P4.SANDBOX_TIMEOUT",
        category=ErrorCategory.RESOURCE,
        message="Container timed out",
        run_id="run_001",
        correlation_id="corr_001",
    )
    event = RunEvent(
        event_type="candidate.validation_failed",
        category=EventCategory.VALIDATION,
        producer="P4.sandbox",
        run_id="run_001",
        correlation_id="corr_001",
        snapshot_id="snap_001",
        candidate_id="cand_001",
        payload={"exit_code": 124, "duration_seconds": 30.0},
        error=err,
    )
    workflow_events: list[RunEvent] = []
    workflow_events.append(event)
    assert workflow_events[0].event_type == "candidate.validation_failed"
    with pytest.raises(TypeError):
        event.payload["exit_code"] = 0  # type: ignore[index]

    mismatched_err = ErrorInfo(
        code="P4.SANDBOX_TIMEOUT",
        category=ErrorCategory.RESOURCE,
        message="Wrong run",
        run_id="run_999",
        correlation_id="corr_001",
    )
    with pytest.raises(ValidationError, match="Attached ErrorInfo.run_id must match"):
        RunEvent(
            event_type="candidate.failed",
            producer="P4",
            run_id="run_001",
            correlation_id="corr_001",
            error=mismatched_err,
        )

    with pytest.raises(ValidationError, match="Unrestricted filesystem path"):
        RunEvent(
            event_type="artifact.exported",
            producer="S3",
            run_id="run_001",
            correlation_id="corr_001",
            payload={"raw_path": "/var/data/model.pkl"},
        )
