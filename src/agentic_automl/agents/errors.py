"""Normalized error codes and F3 ErrorInfo helpers for Section 04 (A1–A4)."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from agentic_automl.contracts import (
    ContractMetadata,
    CorrelationId,
    ErrorCategory,
    ErrorInfo,
    ErrorSeverity,
    RequestId,
    RunId,
    TaskId,
)


class AgentErrorCode(StrEnum):
    """Domain-qualified error codes for A1, A2, A3, and A4."""

    # A1 Orchestration & Workflow Management
    INVALID_STATE_TRANSITION = "A1.INVALID_STATE_TRANSITION"
    STALE_STATE_VERSION = "A1.STALE_STATE_VERSION"
    UNAUTHORIZED_MUTATION = "A1.UNAUTHORIZED_MUTATION"
    DISPATCH_REJECTED = "A1.DISPATCH_REJECTED"
    DEPENDENCY_UNSATISFIED = "A1.DEPENDENCY_UNSATISFIED"
    CONCURRENCY_EXCEEDED = "A1.CONCURRENCY_EXCEEDED"
    FALLBACK_INCOMPATIBLE = "A1.FALLBACK_INCOMPATIBLE"
    BUDGET_EXCEEDED = "A1.BUDGET_EXCEEDED"
    DEADLINE_EXCEEDED = "A1.DEADLINE_EXCEEDED"
    CANCELLED = "A1.CANCELLED"
    CLEANUP_FAILED = "A1.CLEANUP_FAILED"
    REPLAN_LIMIT_EXCEEDED = "A1.REPLAN_LIMIT_EXCEEDED"
    RUN_FAILED = "A1.RUN_FAILED"

    # A2 Experiment Plan Generation
    MISSING_CONTEXT = "A2.MISSING_CONTEXT"
    BLOCKED_BY_D3 = "A2.BLOCKED_BY_D3"
    UNSUPPORTED_PLAN_VERSION = "A2.UNSUPPORTED_PLAN_VERSION"
    ALLOWANCE_EXCEEDED = "A2.ALLOWANCE_EXCEEDED"
    INVALID_PLAN = "A2.INVALID_PLAN"
    CORRECTION_EXHAUSTED = "A2.CORRECTION_EXHAUSTED"
    GENERATION_FAILED = "A2.GENERATION_FAILED"
    PRIVACY_VIOLATION = "A2.PRIVACY_VIOLATION"

    # A3 Adaptive Planning & Candidate Selection
    INVALID_INPUT = "A3.INVALID_INPUT"
    INSUFFICIENT_CANDIDATES = "A3.INSUFFICIENT_CANDIDATES"
    ALLOCATION_EXCEEDS_LIMIT = "A3.ALLOCATION_EXCEEDS_LIMIT"
    TOP_UP_EXHAUSTED = "A3.TOP_UP_EXHAUSTED"

    # A4 Feedback-Driven Planning & Revision
    UNSUPPORTED_OUTCOME_VERSION = "A4.UNSUPPORTED_OUTCOME_VERSION"
    INVALID_OUTCOME = "A4.INVALID_OUTCOME"
    REVISION_REJECTED = "A4.REVISION_REJECTED"
    REPEATED_FAILURE = "A4.REPEATED_FAILURE"
    REVISION_LIMIT_REACHED = "A4.REVISION_LIMIT_REACHED"


class AgentError(Exception):
    """Structured exception carrying an F3 ErrorInfo envelope for A1–A4."""

    def __init__(self, error_info: ErrorInfo) -> None:
        self.error_info = error_info
        super().__init__(error_info.message)


def make_agent_error(
    code: AgentErrorCode,
    message: str,
    *,
    category: ErrorCategory,
    producer: str | None = None,
    severity: ErrorSeverity = ErrorSeverity.ERROR,
    retryable: bool = False,
    details: Mapping[str, Any] | None = None,
    run_id: RunId | None = None,
    task_id: TaskId | None = None,
    request_id: RequestId | None = None,
    correlation_id: CorrelationId | None = None,
    cause: ErrorInfo | None = None,
) -> ErrorInfo:
    """Construct a privacy-safe F3 ErrorInfo envelope owned by an A1–A4 domain."""
    domain_prefix = code.value.split(".", 1)[0]
    eff_producer = producer or domain_prefix
    return ErrorInfo(
        metadata=ContractMetadata(
            schema_name="f3.error_info",
            producer=eff_producer,
            run_id=run_id,
            correlation_id=correlation_id,
            request_id=request_id,
        ),
        code=code.value,
        category=category,
        severity=severity,
        message=message,
        retryable=retryable,
        details=dict(details) if details is not None else {},
        producer=eff_producer,
        run_id=run_id,
        task_id=task_id,
        request_id=request_id,
        correlation_id=correlation_id,
        cause=cause,
    )
