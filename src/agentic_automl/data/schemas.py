"""F3-composed typed schemas, error envelopes, and lifecycle models for D1."""

from __future__ import annotations

import re
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agentic_automl.contracts import (
    BudgetReference,
    ContractMetadata,
    DatasetReference,
    ErrorCategory,
    ErrorInfo,
    ErrorSeverity,
    RequestId,
    RunId,
    UtcDatetime,
    utc_now,
)
from agentic_automl.contracts.metadata import (
    contains_secret_or_unsafe_text,
    validate_safe_logical_locator,
)

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,127}$")


class DataErrorCode(StrEnum):
    """Normalized D1-domain error codes mapped onto F3 ErrorInfo envelopes."""

    UNSUPPORTED_FORMAT = "D1.UNSUPPORTED_FORMAT"
    FILE_UNAVAILABLE = "D1.FILE_UNAVAILABLE"
    EMPTY_DATASET = "D1.EMPTY_DATASET"
    MALFORMED_CSV = "D1.MALFORMED_CSV"
    LIMIT_EXCEEDED = "D1.LIMIT_EXCEEDED"
    PATH_UNSAFE = "D1.PATH_UNSAFE"
    ENCODING_ERROR = "D1.ENCODING_ERROR"
    CONFIRMATION_REQUIRED = "D1.CONFIRMATION_REQUIRED"
    UNSUPPORTED_OBJECTIVE = "D1.UNSUPPORTED_OBJECTIVE"
    TARGET_REQUIRED = "D1.TARGET_REQUIRED"
    INVALID_TARGET = "D1.INVALID_TARGET"
    DATASET_NOT_FOUND = "D1.DATASET_NOT_FOUND"
    VERSION_NOT_FOUND = "D1.VERSION_NOT_FOUND"
    DATASET_UNAVAILABLE = "D1.DATASET_UNAVAILABLE"
    DELETION_BLOCKED = "D1.DELETION_BLOCKED"
    LEASE_REJECTED = "D1.LEASE_REJECTED"
    LEASE_NOT_FOUND = "D1.LEASE_NOT_FOUND"
    INTEGRITY_FAILED = "D1.INTEGRITY_FAILED"


class DataError(Exception):
    """Structured exception carrying an F3 ErrorInfo envelope owned by D1."""

    def __init__(self, error_info: ErrorInfo) -> None:
        self.error_info = error_info
        super().__init__(error_info.message)


def make_data_error(
    code: DataErrorCode,
    message: str,
    *,
    category: ErrorCategory,
    severity: ErrorSeverity = ErrorSeverity.ERROR,
    retryable: bool = False,
    details: Mapping[str, Any] | None = None,
    cause: ErrorInfo | None = None,
) -> ErrorInfo:
    """Construct a privacy-safe F3 ErrorInfo envelope owned by D1."""
    return ErrorInfo(
        metadata=ContractMetadata(schema_name="f3.error_info", producer="D1"),
        code=code.value,
        category=category,
        severity=severity,
        message=message,
        retryable=retryable,
        details=dict(details) if details is not None else {},
        producer="D1",
        cause=cause,
    )


class IntakeSourceKind(StrEnum):
    """Supported input channels for D1 dataset intake."""

    UPLOAD_BYTES = "upload_bytes"
    LOCAL_PATH = "local_path"
    MANAGED_DATASET = "managed_dataset"


class DecisionSource(StrEnum):
    """Provenance distinguishing explicit user choices from system detections."""

    EXPLICIT_USER = "explicit_user"
    USER_CONFIRMED = "user_confirmed"
    SYSTEM_DETECTED = "system_detected"
    SYSTEM_DEFAULT = "system_default"


class AmbiguityKind(StrEnum):
    """Consequential ambiguity categories requiring user confirmation."""

    ENCODING = "encoding"
    DELIMITER = "delimiter"
    HEADER = "header"
    DUPLICATE_REUSE = "duplicate_reuse"
    VERSION_OR_SEPARATE = "version_or_separate"
    TARGET_SELECTION = "target_selection"
    OBJECTIVE_INTENT = "objective_intent"


class DuplicateResolutionAction(StrEnum):
    """Explicit user choices for identical or differing-content dataset matches."""

    REUSE_EXISTING = "reuse_existing"
    NEW_VERSION = "new_version"
    CREATE_SEPARATE = "create_separate"


class DatasetLifecycleState(StrEnum):
    """Authoritative D1 dataset/version deletion lifecycle states."""

    AVAILABLE = "available"
    DELETION_PENDING = "deletion_pending"
    DELETING = "deleting"
    DELETED = "deleted"


class RetentionPolicy(StrEnum):
    """Approved D1 retention policy."""

    KEEP_UNTIL_DELETED = "keep_until_deleted"


class SupportedTaskHint(StrEnum):
    """Supported MVP supervised task hints and unresolved states."""

    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    UNSPECIFIED = "unspecified"
    UNSUPPORTED = "unsupported"


class DeletionScope(StrEnum):
    """Explicit deletion scope required by D1/ST1."""

    VERSION = "version"
    DATASET = "dataset"


class LeaseStatus(StrEnum):
    """Persisted exact-version access-lease states."""

    ACTIVE = "active"
    RELEASED = "released"
    RECONCILED_TERMINATED = "reconciled_terminated"


class RunLivenessState(StrEnum):
    """Authoritative run/process evidence states supplied by A1."""

    ACTIVE = "active"
    COMPLETED = "completed"
    TERMINATED = "terminated"
    MISSING = "missing"
    AMBIGUOUS = "ambiguous"


class ExternalAckStatus(StrEnum):
    """Coordinated cleanup acknowledgement states across D1/D4/E1."""

    PENDING = "pending"
    CONFIRMED = "confirmed"
    FAILED = "failed"


class ParsingDetectionResult(BaseModel):
    """Result of automatic CSV encoding, delimiter, and header detection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    encoding: str = Field(min_length=1, max_length=64)
    encoding_confidence: float = Field(ge=0.0, le=1.0)
    delimiter: str = Field(min_length=1, max_length=1)
    delimiter_confidence: float = Field(ge=0.0, le=1.0)
    has_header: bool
    header_confidence: float = Field(ge=0.0, le=1.0)
    column_names: tuple[str, ...] = Field(min_length=1)
    preview_rows: tuple[tuple[str, ...], ...] = ()
    needs_confirmation: bool
    ambiguities: tuple[AmbiguityKind, ...] = ()
    reasons: tuple[str, ...] = ()


class ParsingConfirmation(BaseModel):
    """Explicit user confirmation or correction for ambiguous CSV parsing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    encoding: str | None = None
    delimiter: str | None = Field(default=None, min_length=1, max_length=1)
    has_header: bool | None = None
    column_names: tuple[str, ...] | None = None
    confirmed_at: UtcDatetime = Field(default_factory=utc_now)
    source: DecisionSource = DecisionSource.USER_CONFIRMED


class ParsingMetadata(BaseModel):
    """Persisted parsing configuration and provenance for an accepted dataset version."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    encoding: str = Field(min_length=1, max_length=64)
    delimiter: str = Field(min_length=1, max_length=1)
    has_header: bool
    column_names: tuple[str, ...] = Field(min_length=1)
    row_count: int = Field(ge=1)
    column_count: int = Field(ge=1)
    decision_source: DecisionSource
    confirmed_ambiguities: tuple[AmbiguityKind, ...] = ()


class DuplicateResolutionChoice(BaseModel):
    """Explicit user choice when content matches or collides with an existing dataset."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    action: DuplicateResolutionAction
    target_dataset_id: str | None = None
    target_version_id: str | None = None
    reason: str | None = Field(default=None, max_length=512)
    decided_at: UtcDatetime = Field(default_factory=utc_now)


class DatasetVersionRecord(BaseModel):
    """Immutable metadata record for one accepted dataset version owned by D1."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    dataset_id: str = Field(min_length=2, max_length=128)
    version_id: str = Field(min_length=2, max_length=128)
    content_hash: str = Field(min_length=64, max_length=64)
    storage_locator: str = Field(min_length=1, max_length=256)
    original_filename: str = Field(min_length=1, max_length=255)
    size_bytes: int = Field(ge=1)
    parsing: ParsingMetadata
    lifecycle_state: DatasetLifecycleState = DatasetLifecycleState.AVAILABLE
    created_at: UtcDatetime = Field(default_factory=utc_now)
    deleted_at: UtcDatetime | None = None

    @field_validator("dataset_id", "version_id")
    @classmethod
    def _validate_ids(cls, value: str) -> str:
        if not _SAFE_ID_RE.fullmatch(value):
            raise ValueError("dataset_id and version_id must match [A-Za-z0-9][A-Za-z0-9._-]")
        return value

    @field_validator("content_hash", mode="before")
    @classmethod
    def _normalize_hash(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("content_hash")
    @classmethod
    def _validate_hash(cls, value: str) -> str:
        if not _SHA256_HEX_RE.fullmatch(value):
            raise ValueError("content_hash must be a 64-char lowercase SHA-256 hex digest")
        return value

    @field_validator("storage_locator")
    @classmethod
    def _validate_locator(cls, value: str) -> str:
        return validate_safe_logical_locator(value)

    def to_f3_reference(self, *, profile_reference: str | None = None) -> DatasetReference:
        """Convert this D1 version record into an F3-owned DatasetReference."""
        return DatasetReference(
            dataset_id=self.dataset_id,
            dataset_version=self.version_id,
            fingerprint_sha256=self.content_hash,
            profile_reference=profile_reference,
            row_count=self.parsing.row_count,
            column_count=self.parsing.column_count,
        )


class DatasetRecord(BaseModel):
    """Logical dataset aggregate containing immutable ordered versions."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="d1.dataset_record", producer="D1")
    )
    dataset_id: str = Field(min_length=2, max_length=128)
    name: str = Field(min_length=1, max_length=128)
    retention_policy: RetentionPolicy = RetentionPolicy.KEEP_UNTIL_DELETED
    lifecycle_state: DatasetLifecycleState = DatasetLifecycleState.AVAILABLE
    current_version_id: str = Field(min_length=2, max_length=128)
    versions: tuple[DatasetVersionRecord, ...] = Field(min_length=1)
    created_at: UtcDatetime = Field(default_factory=utc_now)
    updated_at: UtcDatetime = Field(default_factory=utc_now)
    deleted_at: UtcDatetime | None = None


class IntakeResult(BaseModel):
    """Structured outcome returned by D1 dataset intake and selection operations."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="d1.intake_result", producer="D1")
    )
    accepted: bool
    needs_confirmation: bool = False
    ambiguities: tuple[AmbiguityKind, ...] = ()
    dataset_record: DatasetRecord | None = None
    version_record: DatasetVersionRecord | None = None
    dataset_reference: DatasetReference | None = None
    detection: ParsingDetectionResult | None = None
    matched_dataset_id: str | None = None
    matched_version_id: str | None = None
    duplicate_match_kind: str | None = None
    reused_existing: bool = False
    error: ErrorInfo | None = None


class TargetSuggestion(BaseModel):
    """Evidence-backed target suggestion supplied from D2/D3 without overriding user choice."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    column_name: str = Field(min_length=1, max_length=128)
    source_domain: str = Field(min_length=2, max_length=16)
    reason: str = Field(min_length=1, max_length=512)
    task_hint: SupportedTaskHint = SupportedTaskHint.UNSPECIFIED


class ResourcePreferences(BaseModel):
    """Optional user-supplied budget/resource preferences forwarded to A1."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    timeout_seconds: float | None = Field(default=None, gt=0)
    max_candidates: int | None = Field(default=None, ge=1)
    max_trials: int | None = Field(default=None, ge=1)


class ConfirmationProvenance(BaseModel):
    """Audit record distinguishing explicit user decisions from system suggestions."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    field_name: str = Field(min_length=1, max_length=64)
    source: DecisionSource
    confirmed_at: UtcDatetime = Field(default_factory=utc_now)
    note: str | None = Field(default=None, max_length=256)


class NormalizedUserRequest(BaseModel):
    """D1 normalized ML request composing F3 DatasetReference and RequestId."""

    # Preserve verbatim objective_original without automatic whitespace stripping.
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=False)

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(
            schema_name="d1.normalized_user_request", producer="D1"
        )
    )
    request_id: RequestId
    dataset_reference: DatasetReference
    objective_original: str = Field(min_length=1, max_length=4000)
    task_hint: SupportedTaskHint
    target_column: str = Field(min_length=1, max_length=256)
    target_confirmation_source: DecisionSource
    metric_preference: str | None = Field(default=None, max_length=128)
    resource_preferences: ResourcePreferences | None = None
    parsing: ParsingMetadata
    confirmations: tuple[ConfirmationProvenance, ...] = ()
    created_at: UtcDatetime = Field(default_factory=utc_now)

    @field_validator("objective_original")
    @classmethod
    def _validate_objective_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("objective_original must not be empty or whitespace")
        unsafe_reason = contains_secret_or_unsafe_text(value)
        if unsafe_reason is not None:
            raise ValueError(f"objective_original is unsafe ({unsafe_reason})")
        return value

    @field_validator("target_column")
    @classmethod
    def _validate_target_column(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("target_column must not be empty")
        return value

    @model_validator(mode="after")
    def _validate_request_invariants(self) -> NormalizedUserRequest:
        if self.metadata.schema_name != "d1.normalized_user_request":
            raise ValueError(
                "NormalizedUserRequest schema_name must be 'd1.normalized_user_request'"
            )
        if self.task_hint not in {SupportedTaskHint.CLASSIFICATION, SupportedTaskHint.REGRESSION}:
            raise ValueError(
                "NormalizedUserRequest.task_hint must be 'classification' or 'regression'"
            )
        if self.target_confirmation_source not in {
            DecisionSource.EXPLICIT_USER,
            DecisionSource.USER_CONFIRMED,
        }:
            raise ValueError("target_confirmation_source must be user-confirmed")
        if self.target_column not in self.parsing.column_names:
            raise ValueError("target_column must exist in parsing.column_names")
        if (
            self.metadata.request_id is not None
            and self.metadata.request_id != self.request_id
        ):
            raise ValueError("metadata.request_id must match request_id")
        return self

    def to_budget_reference(self, budget_id: str) -> BudgetReference | None:
        """Build an F3 BudgetReference when resource preferences were provided."""
        if self.resource_preferences is None:
            return None
        return BudgetReference(
            budget_id=budget_id,
            timeout_seconds=self.resource_preferences.timeout_seconds,
            max_candidates=self.resource_preferences.max_candidates,
            max_trials=self.resource_preferences.max_trials,
        )


class DatasetAccessLease(BaseModel):
    """Persisted exact-version run-scoped dataset access lease (D1.5)."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    lease_id: str = Field(min_length=3, max_length=128)
    dataset_id: str = Field(min_length=2, max_length=128)
    version_id: str = Field(min_length=2, max_length=128)
    run_id: RunId
    holder: str = Field(min_length=1, max_length=64)
    status: LeaseStatus = LeaseStatus.ACTIVE
    owner_pid: int | None = Field(default=None, ge=1)
    container_name: str | None = Field(default=None, max_length=128)
    heartbeat_count: int = Field(default=0, ge=0)
    acquired_at: UtcDatetime = Field(default_factory=utc_now)
    last_heartbeat_at: UtcDatetime = Field(default_factory=utc_now)
    released_at: UtcDatetime | None = None
    release_reason: str | None = Field(default=None, max_length=256)


class DeletionAckResult(BaseModel):
    """Explicit acknowledgement status from D1, D4, or E1 for exact dataset versions."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    domain: str = Field(min_length=2, max_length=16)
    status: ExternalAckStatus
    affected_version_ids: tuple[str, ...] = Field(min_length=1)
    reason: str | None = Field(default=None, max_length=512)
    updated_at: UtcDatetime = Field(default_factory=utc_now)


class DeletionJournalEntry(BaseModel):
    """D1 durable deletion journal entry surviving restart recovery (D1.5)."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="d1.deletion_journal", producer="D1")
    )
    deletion_id: str = Field(min_length=3, max_length=128)
    dataset_id: str = Field(min_length=2, max_length=128)
    scope: DeletionScope
    affected_version_ids: tuple[str, ...] = Field(min_length=1)
    lifecycle_state: DatasetLifecycleState
    original_data_ack: DeletionAckResult
    d4_mapping_ack: DeletionAckResult
    e1_history_ack: DeletionAckResult
    retry_count: int = Field(default=0, ge=0)
    max_retries: int = Field(default=5, ge=1, le=50)
    retry_exhausted: bool = False
    required_steps: tuple[str, ...] = (
        "D1:original_data",
        "D4:protected_mappings",
        "E1:history_references",
    )
    last_error: ErrorInfo | None = None
    warning: str | None = Field(default=None, max_length=512)
    created_at: UtcDatetime = Field(default_factory=utc_now)
    updated_at: UtcDatetime = Field(default_factory=utc_now)
    completed_at: UtcDatetime | None = None

    @property
    def is_complete(self) -> bool:
        """Return True only when DELETED is recorded with all three confirmations."""
        return (
            self.lifecycle_state == DatasetLifecycleState.DELETED
            and self.original_data_ack.status == ExternalAckStatus.CONFIRMED
            and self.d4_mapping_ack.status == ExternalAckStatus.CONFIRMED
            and self.e1_history_ack.status == ExternalAckStatus.CONFIRMED
        )
