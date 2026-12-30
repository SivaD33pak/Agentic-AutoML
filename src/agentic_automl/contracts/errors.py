"""Common ErrorInfo envelope and correlation-preserving wrapping helper (F3.3)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agentic_automl.contracts.identifiers import (
    CorrelationId,
    RequestId,
    RunId,
    TaskId,
)
from agentic_automl.contracts.metadata import (
    ContractMetadata,
    SafeMetadataMap,
    UtcDatetime,
    contains_secret_or_unsafe_text,
    empty_safe_mapping,
    utc_now,
    validate_producer_name,
)

_ERROR_CODE_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,31}\.[A-Z][A-Z0-9_]{1,63}$")


class ErrorCategory(StrEnum):
    """High-level normalized error categories across Agentic AutoML domains."""

    VALIDATION = "validation"
    CONFIGURATION = "configuration"
    PROVIDER = "provider"
    EXECUTION = "execution"
    PERSISTENCE = "persistence"
    PRIVACY = "privacy"
    RESOURCE = "resource"
    CONTRACT = "contract"
    INTERNAL = "internal"


class ErrorSeverity(StrEnum):
    """Severity levels for structured ErrorInfo envelopes."""

    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class ErrorInfo(BaseModel):
    """Common structured error envelope preserving domain-qualified identity and correlation.

    F3 defines representation only; owning domains define error codes and A1/owners decide retry
    and recovery policies.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="f3.error_info")
    )
    code: str = Field(min_length=4, max_length=97)
    domain: str | None = None
    category: ErrorCategory
    severity: ErrorSeverity = ErrorSeverity.ERROR
    message: str = Field(min_length=1, max_length=2000)
    retryable: bool | None = None
    details: SafeMetadataMap = Field(default_factory=empty_safe_mapping)
    producer: str | None = None
    run_id: RunId | None = None
    task_id: TaskId | None = None
    request_id: RequestId | None = None
    correlation_id: CorrelationId | None = None
    occurred_at: UtcDatetime = Field(default_factory=utc_now)
    origin_code: str | None = None
    origin_domain: str | None = None
    cause: ErrorInfo | None = None

    @field_validator("code")
    @classmethod
    def _validate_code(cls, value: str) -> str:
        if not _ERROR_CODE_RE.fullmatch(value):
            raise ValueError(
                "ErrorInfo.code must be domain-qualified like 'P4.VALIDATION_FAILED' "
                "(pattern ^[A-Z][A-Z0-9_]{0,31}\\.[A-Z][A-Z0-9_]{1,63}$)"
            )
        return value

    @field_validator("message")
    @classmethod
    def _validate_safe_message(cls, value: str) -> str:
        unsafe_reason = contains_secret_or_unsafe_text(value)
        if unsafe_reason is not None:
            raise ValueError(f"ErrorInfo.message is unsafe ({unsafe_reason})")
        return value

    @field_validator("producer")
    @classmethod
    def _validate_producer(cls, value: str | None) -> str | None:
        return validate_producer_name(value)

    @model_validator(mode="after")
    def _validate_and_derive_origin(self) -> ErrorInfo:
        if self.metadata.schema_name != "f3.error_info":
            raise ValueError("ErrorInfo metadata.schema_name must be 'f3.error_info'")

        expected_domain = self.code.split(".", 1)[0]
        if self.domain is None:
            object.__setattr__(self, "domain", expected_domain)
        elif self.domain != expected_domain:
            raise ValueError(
                f"ErrorInfo.domain '{self.domain}' must match code prefix '{expected_domain}'"
            )

        if self.cause is not None:
            expected_origin_code = self.cause.origin_code or self.cause.code
            expected_origin_domain = self.cause.origin_domain or self.cause.domain
            if self.origin_code is None:
                object.__setattr__(self, "origin_code", expected_origin_code)
            elif self.origin_code != expected_origin_code:
                raise ValueError(
                    "ErrorInfo.origin_code must preserve cause's originating code "
                    f"'{expected_origin_code}'"
                )
            if self.origin_domain is None:
                object.__setattr__(self, "origin_domain", expected_origin_domain)
            elif self.origin_domain != expected_origin_domain:
                raise ValueError(
                    "ErrorInfo.origin_domain must preserve cause's originating domain "
                    f"'{expected_origin_domain}'"
                )
        else:
            if self.origin_code is None:
                object.__setattr__(self, "origin_code", self.code)
            elif self.origin_code != self.code:
                raise ValueError(
                    "ErrorInfo.origin_code must match code when no cause is attached"
                )
            if self.origin_domain is None:
                object.__setattr__(self, "origin_domain", expected_domain)
            elif self.origin_domain != expected_domain:
                raise ValueError(
                    "ErrorInfo.origin_domain must match domain when no cause is attached"
                )

        for field_name in ("run_id", "correlation_id", "request_id"):
            meta_val = getattr(self.metadata, field_name)
            own_val = getattr(self, field_name)
            if meta_val is not None and own_val is not None and meta_val != own_val:
                raise ValueError(
                    f"ErrorInfo metadata.{field_name} must match {field_name} when both are set"
                )

        return self


ErrorInfo.model_rebuild()


def wrap_error(
    original: ErrorInfo,
    *,
    code: str,
    message: str,
    category: ErrorCategory | None = None,
    severity: ErrorSeverity | None = None,
    producer: str | None = None,
    details: Mapping[str, Any] | None = None,
    retryable: bool | None = None,
    occurred_at: UtcDatetime | None = None,
) -> ErrorInfo:
    """Wrap an ErrorInfo while preserving its originating domain/code and correlation IDs."""
    return ErrorInfo(
        metadata=ContractMetadata(
            schema_name="f3.error_info",
            producer=producer,
            run_id=original.run_id,
            correlation_id=original.correlation_id,
            request_id=original.request_id,
        ),
        code=code,
        category=category if category is not None else original.category,
        severity=severity if severity is not None else original.severity,
        message=message,
        retryable=retryable if retryable is not None else original.retryable,
        details=dict(details) if details is not None else {},
        producer=producer,
        run_id=original.run_id,
        task_id=original.task_id,
        request_id=original.request_id,
        correlation_id=original.correlation_id,
        occurred_at=occurred_at if occurred_at is not None else utc_now(),
        cause=original,
    )
