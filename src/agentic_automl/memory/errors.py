"""Structured F3-aligned error codes and exception envelopes for E1–E3."""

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
    RunId,
)


class MemoryErrorCode(StrEnum):
    """Normalized E1–E3 error codes mapped onto F3 ErrorInfo."""

    MIGRATION_FAILED = "E1.MIGRATION_FAILED"
    PERSISTENCE_FAILED = "E1.PERSISTENCE_FAILED"
    INTEGRITY_FAILED = "E1.INTEGRITY_FAILED"
    DUPLICATE_RECORD = "E1.DUPLICATE_RECORD"
    NOT_FOUND = "E1.NOT_FOUND"
    INVALID_METRIC_CONTEXT = "E1.INVALID_METRIC_CONTEXT"
    INVALID_LIFECYCLE_STATUS = "E1.INVALID_LIFECYCLE_STATUS"
    PRIVACY_VIOLATION = "E1.PRIVACY_VIOLATION"
    FINAL_TEST_ACCESS_FORBIDDEN = "E1.FINAL_TEST_ACCESS_FORBIDDEN"
    RETRIEVAL_UNAVAILABLE = "E2.RETRIEVAL_UNAVAILABLE"
    INVALID_QUERY = "E2.INVALID_QUERY"
    PLANNING_INTEGRATION_ERROR = "E3.PLANNING_INTEGRATION_ERROR"


class MemoryError(Exception):
    """Exception carrying a privacy-safe F3 ErrorInfo envelope for E1–E3."""

    def __init__(self, error_info: ErrorInfo) -> None:
        self.error_info = error_info
        super().__init__(error_info.message)


def make_memory_error(
    code: MemoryErrorCode,
    message: str,
    *,
    category: ErrorCategory,
    producer: str = "E1",
    severity: ErrorSeverity = ErrorSeverity.ERROR,
    retryable: bool = False,
    run_id: RunId | None = None,
    correlation_id: CorrelationId | None = None,
    details: Mapping[str, Any] | None = None,
    cause: ErrorInfo | None = None,
) -> ErrorInfo:
    """Construct a privacy-safe F3 ErrorInfo envelope owned by E1/E2/E3."""
    return ErrorInfo(
        metadata=ContractMetadata(
            schema_name="f3.error_info",
            producer=producer,
            run_id=run_id,
            correlation_id=correlation_id,
        ),
        code=code.value,
        category=category,
        severity=severity,
        message=message,
        retryable=retryable,
        run_id=run_id,
        correlation_id=correlation_id,
        details=dict(details) if details is not None else {},
        producer=producer,
        cause=cause,
    )
