"""Normalized P1-P3 error codes and F3 ErrorInfo helpers."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from agentic_automl.contracts import (
    ContractMetadata,
    ErrorCategory,
    ErrorInfo,
    ErrorSeverity,
)


class PipelineErrorCode(StrEnum):
    """Domain-qualified error codes for P1, P2, and P3."""

    # P1 — Specification & Registry
    UNSUPPORTED_SCHEMA_VERSION = "P1.UNSUPPORTED_SCHEMA_VERSION"
    UNSUPPORTED_REGISTRY_VERSION = "P1.UNSUPPORTED_REGISTRY_VERSION"
    TASK_NOT_READY = "P1.TASK_NOT_READY"
    UNKNOWN_COMPONENT = "P1.UNKNOWN_COMPONENT"
    INVALID_ROLE = "P1.INVALID_ROLE"
    TASK_INCOMPATIBLE = "P1.TASK_INCOMPATIBLE"
    INVALID_PARAMETER = "P1.INVALID_PARAMETER"
    COLUMN_MAPPING_INVALID = "P1.COLUMN_MAPPING_INVALID"
    DEPENDENCY_UNAVAILABLE = "P1.DEPENDENCY_UNAVAILABLE"
    COMPATIBILITY_FAILED = "P1.COMPATIBILITY_FAILED"

    # P2 — Dynamic Preprocessing Construction
    CONSTRUCTION_FAILED = "P2.CONSTRUCTION_FAILED"
    COLUMN_MAPPING_FAILED = "P2.COLUMN_MAPPING_FAILED"
    UNMAPPED_COLUMNS = "P2.UNMAPPED_COLUMNS"
    ORDINAL_ORDER_REQUIRED = "P2.ORDINAL_ORDER_REQUIRED"

    # P3 — Complete Pipeline Assembly
    ASSEMBLY_FAILED = "P3.ASSEMBLY_FAILED"
    ESTIMATOR_UNAVAILABLE = "P3.ESTIMATOR_UNAVAILABLE"
    CONFIG_MISMATCH = "P3.CONFIG_MISMATCH"
    FITTED_STATE_DETECTED = "P3.FITTED_STATE_DETECTED"


class PipelineError(Exception):
    """Structured exception raised by P1, P2, or P3 carrying an F3 ErrorInfo envelope."""

    def __init__(self, error_info: ErrorInfo) -> None:
        self.error_info = error_info
        super().__init__(f"[{error_info.code}] {error_info.message}")


def make_pipeline_error(
    code: PipelineErrorCode,
    message: str,
    *,
    category: ErrorCategory,
    producer: str,
    severity: ErrorSeverity = ErrorSeverity.ERROR,
    retryable: bool = False,
    details: Mapping[str, Any] | None = None,
    cause: ErrorInfo | None = None,
) -> ErrorInfo:
    """Construct a privacy-safe F3 ErrorInfo envelope for P1, P2, or P3."""
    return ErrorInfo(
        metadata=ContractMetadata(schema_name="f3.error_info", producer=producer),
        code=code.value,
        category=category,
        severity=severity,
        message=message,
        retryable=retryable,
        details=dict(details) if details is not None else {},
        producer=producer,
        cause=cause,
    )
