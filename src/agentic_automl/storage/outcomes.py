"""Structured storage outcomes, OS error classification, and bounded retries (ST1.1)."""

from __future__ import annotations

import errno
import time
from collections.abc import Callable, Mapping
from enum import StrEnum
from typing import Any, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agentic_automl.contracts import (
    ChecksumInfo,
    ContractMetadata,
    ErrorCategory,
    ErrorInfo,
    ErrorSeverity,
    SafeMetadataMap,
    UtcDatetime,
    empty_safe_mapping,
    utc_now,
    wrap_error,
)
from agentic_automl.contracts.metadata import validate_safe_logical_locator

T = TypeVar("T")

_TRANSIENT_WINERRORS = frozenset({5, 32, 33})
_DISK_FULL_WINERRORS = frozenset({39, 112})
_UNSUPPORTED_WINERRORS = frozenset({1, 17, 50})


class StorageErrorCode(StrEnum):
    """Normalized ST1 error codes aligned with F3 ErrorInfo conventions."""

    PATH_ESCAPE = "ST1.PATH_ESCAPE"
    PERMISSION_DENIED = "ST1.PERMISSION_DENIED"
    PATH_UNAVAILABLE = "ST1.PATH_UNAVAILABLE"
    DISK_FULL = "ST1.DISK_FULL"
    INTEGRITY_MISMATCH = "ST1.INTEGRITY_MISMATCH"
    CORRUPTION_DETECTED = "ST1.CORRUPTION_DETECTED"
    UNSUPPORTED_OPERATION = "ST1.UNSUPPORTED_OPERATION"
    IO_FAILURE = "ST1.IO_FAILURE"
    RETRY_EXHAUSTED = "ST1.RETRY_EXHAUSTED"
    INVALID_ARGUMENT = "ST1.INVALID_ARGUMENT"


class StorageOperationStatus(StrEnum):
    """Structured outcome state for low-level ST1 filesystem operations."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    NO_OP = "no_op"


class StorageError(Exception):
    """Exception carrying a structured, privacy-safe F3 ErrorInfo envelope."""

    def __init__(self, error_info: ErrorInfo) -> None:
        self.error_info = error_info
        super().__init__(error_info.message)


class RetryPolicy(BaseModel):
    """Bounded retry and exponential backoff configuration for transient FS errors."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_attempts: int = Field(default=3, ge=1, le=10)
    initial_delay_seconds: float = Field(default=0.02, ge=0.0, le=5.0)
    backoff_multiplier: float = Field(default=2.0, ge=1.0, le=5.0)
    max_delay_seconds: float = Field(default=0.5, ge=0.0, le=10.0)

    def delay_for_attempt(self, attempt_index: int) -> float:
        """Compute bounded sleep duration for a zero-based retry index."""
        if attempt_index < 0:
            raise ValueError("attempt_index must be >= 0")
        raw = self.initial_delay_seconds * (self.backoff_multiplier**attempt_index)
        return float(min(self.max_delay_seconds, raw))


class PlatformDurabilityInfo(BaseModel):
    """Honest record of durability guarantees and platform limits for a write."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    platform: str = Field(min_length=1, max_length=32)
    file_fsync_performed: bool
    directory_fsync_performed: bool
    atomic_replace_used: bool
    durability_note: str = Field(min_length=1, max_length=512)


class StorageOutcome(BaseModel):
    """Structured F3-composed outcome for ST1 filesystem and integrity operations."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="st1.storage_outcome", producer="ST1")
    )
    operation: str = Field(min_length=1, max_length=64)
    status: StorageOperationStatus
    logical_target: str | None = None
    attempts: int = Field(default=1, ge=0)
    bytes_processed: int | None = Field(default=None, ge=0)
    checksum: ChecksumInfo | None = None
    durability: PlatformDurabilityInfo | None = None
    completed_at: UtcDatetime = Field(default_factory=utc_now)
    details: SafeMetadataMap = Field(default_factory=empty_safe_mapping)
    error: ErrorInfo | None = None

    @field_validator("logical_target")
    @classmethod
    def _validate_logical_target(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_safe_logical_locator(value)

    @property
    def ok(self) -> bool:
        """Return True for SUCCEEDED and NO_OP outcomes."""
        return self.status in {StorageOperationStatus.SUCCEEDED, StorageOperationStatus.NO_OP}

    @model_validator(mode="after")
    def _validate_invariants(self) -> StorageOutcome:
        if self.metadata.schema_name != "st1.storage_outcome":
            raise ValueError("StorageOutcome metadata.schema_name must be 'st1.storage_outcome'")
        if self.status == StorageOperationStatus.FAILED and self.error is None:
            raise ValueError("Failed StorageOutcome must include an ErrorInfo")
        if self.status != StorageOperationStatus.FAILED and self.error is not None:
            raise ValueError("Non-failed StorageOutcome must not attach an ErrorInfo")
        return self


def make_storage_error(
    code: StorageErrorCode,
    message: str,
    *,
    category: ErrorCategory,
    severity: ErrorSeverity = ErrorSeverity.ERROR,
    retryable: bool = False,
    details: Mapping[str, Any] | None = None,
    cause: ErrorInfo | None = None,
) -> ErrorInfo:
    """Construct a privacy-safe F3 ErrorInfo owned by ST1."""
    return ErrorInfo(
        metadata=ContractMetadata(schema_name="f3.error_info", producer="ST1"),
        code=code.value,
        category=category,
        severity=severity,
        message=message,
        retryable=retryable,
        details=dict(details) if details is not None else {},
        producer="ST1",
        cause=cause,
    )


def is_transient_os_error(exc: OSError) -> bool:
    """Return True if an OSError represents transient lock/busy contention."""
    winerr = getattr(exc, "winerror", None)
    if winerr in _TRANSIENT_WINERRORS:
        return True
    err = exc.errno
    transient_errnos = {errno.EAGAIN, errno.EBUSY, errno.EINTR}
    etxtbsy = getattr(errno, "ETXTBSY", None)
    if etxtbsy is not None:
        transient_errnos.add(etxtbsy)
    return err in transient_errnos


def classify_os_error(
    exc: OSError,
    *,
    operation: str,
    logical_target: str | None = None,
) -> ErrorInfo:
    """Map an OSError into a normalized, path-safe ST1 ErrorInfo."""
    err = exc.errno
    winerr = getattr(exc, "winerror", None)
    transient = is_transient_os_error(exc)

    details: dict[str, Any] = {
        "operation": operation,
        "os_error_type": type(exc).__name__,
    }
    if err is not None:
        details["errno"] = err
    if winerr is not None:
        details["winerror"] = winerr
    if logical_target is not None:
        details["logical_target"] = logical_target

    edquot = getattr(errno, "EDQUOT", None)
    disk_full_errnos = {errno.ENOSPC}
    if edquot is not None:
        disk_full_errnos.add(edquot)

    unsupported_errnos = {errno.EXDEV}
    for attr in ("ENOTSUP", "EOPNOTSUPP"):
        val = getattr(errno, attr, None)
        if val is not None:
            unsupported_errnos.add(val)

    if err in disk_full_errnos or winerr in _DISK_FULL_WINERRORS:
        return make_storage_error(
            StorageErrorCode.DISK_FULL,
            f"Storage operation '{operation}' failed due to insufficient disk space or quota",
            category=ErrorCategory.RESOURCE,
            retryable=False,
            details=details,
        )

    if err in unsupported_errnos or winerr in _UNSUPPORTED_WINERRORS:
        return make_storage_error(
            StorageErrorCode.UNSUPPORTED_OPERATION,
            f"Storage operation '{operation}' is not supported by the target filesystem",
            category=ErrorCategory.EXECUTION,
            retryable=False,
            details=details,
        )

    if isinstance(exc, PermissionError) or err in {errno.EACCES, errno.EPERM} or (
        winerr in _TRANSIENT_WINERRORS
    ):
        return make_storage_error(
            StorageErrorCode.PERMISSION_DENIED,
            f"Storage operation '{operation}' failed due to filesystem permissions or file lock",
            category=ErrorCategory.PERSISTENCE,
            retryable=transient,
            details=details,
        )

    if isinstance(
        exc,
        (FileNotFoundError, IsADirectoryError, NotADirectoryError, FileExistsError),
    ) or err in {errno.ENOENT, errno.ENOTDIR, errno.EISDIR, errno.EEXIST}:
        return make_storage_error(
            StorageErrorCode.PATH_UNAVAILABLE,
            f"Target path is unavailable for storage operation '{operation}'",
            category=ErrorCategory.PERSISTENCE,
            retryable=False,
            details=details,
        )

    return make_storage_error(
        StorageErrorCode.IO_FAILURE,
        f"Storage operation '{operation}' failed due to an I/O error",
        category=ErrorCategory.PERSISTENCE,
        retryable=transient,
        details=details,
    )


def run_with_bounded_retry(
    fn: Callable[[], T],
    *,
    operation: str,
    policy: RetryPolicy | None = None,
    logical_target: str | None = None,
    is_retryable: Callable[[OSError], bool] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[T | None, int, ErrorInfo | None]:
    """Execute a low-level filesystem operation with bounded retries on transient failures."""
    effective_policy = policy if policy is not None else RetryPolicy()
    retry_check = is_retryable if is_retryable is not None else is_transient_os_error

    for attempt in range(1, effective_policy.max_attempts + 1):
        try:
            return fn(), attempt, None
        except NotImplementedError:
            err = make_storage_error(
                StorageErrorCode.UNSUPPORTED_OPERATION,
                f"Storage operation '{operation}' is not supported on this platform",
                category=ErrorCategory.EXECUTION,
                retryable=False,
                details={
                    "operation": operation,
                    **({"logical_target": logical_target} if logical_target else {}),
                },
            )
            return None, attempt, err
        except OSError as exc:
            classified = classify_os_error(
                exc,
                operation=operation,
                logical_target=logical_target,
            )
            if not retry_check(exc):
                return None, attempt, classified
            if attempt < effective_policy.max_attempts:
                delay = effective_policy.delay_for_attempt(attempt - 1)
                if delay > 0.0:
                    sleep_fn(delay)
                continue
            exhausted = wrap_error(
                classified,
                code=StorageErrorCode.RETRY_EXHAUSTED,
                message=(
                    f"Storage operation '{operation}' exhausted {attempt} bounded retry attempts"
                ),
                category=ErrorCategory.PERSISTENCE,
                producer="ST1",
                retryable=False,
                details={
                    "operation": operation,
                    "attempts": attempt,
                    **({"logical_target": logical_target} if logical_target else {}),
                },
            )
            return None, attempt, exhausted

    raise AssertionError("Unreachable retry loop exit")  # pragma: no cover
