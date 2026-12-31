"""S3 Typed error codes and F3 ErrorInfo helpers for artifact management."""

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


class ArtifactErrorCode(StrEnum):
    """Normalized S3 error codes mapped onto F3 ErrorInfo envelopes."""

    UNAUTHORIZED_PACKAGING = "S3.UNAUTHORIZED_PACKAGING"
    UNFITTED_PIPELINE = "S3.UNFITTED_PIPELINE"
    INCOMPLETE_PIPELINE = "S3.INCOMPLETE_PIPELINE"
    SCHEMA_MISMATCH = "S3.SCHEMA_MISMATCH"
    MANIFEST_INVALID = "S3.MANIFEST_INVALID"
    VERSION_CONFLICT = "S3.VERSION_CONFLICT"
    STORAGE_FAILED = "S3.STORAGE_FAILED"
    PATH_UNSAFE = "S3.PATH_UNSAFE"
    VERIFICATION_FAILED = "S3.VERIFICATION_FAILED"
    CHECKSUM_MISMATCH = "S3.CHECKSUM_MISMATCH"
    UNTRUSTED_ARTIFACT = "S3.UNTRUSTED_ARTIFACT"
    SMOKE_TEST_FAILED = "S3.SMOKE_TEST_FAILED"
    ARTIFACT_NOT_FOUND = "S3.ARTIFACT_NOT_FOUND"
    ARTIFACT_UNAVAILABLE = "S3.ARTIFACT_UNAVAILABLE"
    EXPORT_FORBIDDEN = "S3.EXPORT_FORBIDDEN"


class ArtifactError(Exception):
    """Domain exception raised by S3 carrying a privacy-safe F3 ErrorInfo."""

    def __init__(self, error_info: ErrorInfo) -> None:
        super().__init__(error_info.message)
        self.error_info = error_info


def make_artifact_error(
    code: ArtifactErrorCode,
    message: str,
    *,
    category: ErrorCategory,
    severity: ErrorSeverity = ErrorSeverity.ERROR,
    retryable: bool = False,
    details: Mapping[str, Any] | None = None,
    cause: ErrorInfo | None = None,
) -> ErrorInfo:
    """Construct a privacy-safe F3 ErrorInfo envelope owned by S3."""
    return ErrorInfo(
        metadata=ContractMetadata(schema_name="f3.error_info", producer="S3"),
        code=code.value,
        category=category,
        severity=severity,
        message=message,
        retryable=retryable,
        details=dict(details) if details is not None else {},
        producer="S3",
        cause=cause,
    )
