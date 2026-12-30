"""F3-composed typed schemas and error envelopes for D4 Privacy Control."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agentic_automl.contracts import (
    ContractMetadata,
    DatasetReference,
    ErrorCategory,
    ErrorInfo,
    ErrorSeverity,
    PrivacyDecisionReference,
    PrivacyDecisionStatus,
    RunId,
    UtcDatetime,
    utc_now,
)
from agentic_automl.contracts.metadata import validate_safe_logical_locator
from agentic_automl.data import AccuracyLabel, LogicalColumnType


class PrivacyErrorCode(StrEnum):
    """Normalized D4 privacy and policy error codes mapped onto F3 ErrorInfo."""

    INVALID_DESTINATION = "D4.INVALID_DESTINATION"
    EXTERNAL_DESTINATION_BLOCKED = "D4.EXTERNAL_DESTINATION_BLOCKED"
    INCOMPLETE_EVIDENCE = "D4.INCOMPLETE_EVIDENCE"
    SANITIZATION_FAILED = "D4.SANITIZATION_FAILED"
    VALIDATION_FAILED = "D4.VALIDATION_FAILED"
    MAPPING_UNAVAILABLE = "D4.MAPPING_UNAVAILABLE"
    MAPPING_VERSION_MISMATCH = "D4.MAPPING_VERSION_MISMATCH"
    DATASET_MISMATCH = "D4.DATASET_MISMATCH"
    INVALID_OVERRIDE = "D4.INVALID_OVERRIDE"
    PERSISTENCE_FAILED = "D4.PERSISTENCE_FAILED"


class PrivacyError(Exception):
    """Structured exception carrying an F3 ErrorInfo envelope owned by D4."""

    def __init__(self, error_info: ErrorInfo) -> None:
        self.error_info = error_info
        super().__init__(error_info.message)


def make_privacy_error(
    code: PrivacyErrorCode,
    message: str,
    *,
    category: ErrorCategory,
    severity: ErrorSeverity = ErrorSeverity.ERROR,
    retryable: bool = False,
    details: Mapping[str, Any] | None = None,
    cause: ErrorInfo | None = None,
) -> ErrorInfo:
    """Construct a privacy-safe F3 ErrorInfo envelope owned by D4."""
    return ErrorInfo(
        metadata=ContractMetadata(schema_name="f3.error_info", producer="D4"),
        code=code.value,
        category=category,
        severity=severity,
        message=message,
        retryable=retryable,
        details=dict(details) if details is not None else {},
        producer="D4",
        cause=cause,
    )


class SensitiveCategory(StrEnum):
    """Categories of potentially sensitive information tracked by D4.1."""

    DIRECT_IDENTIFIER = "direct_identifier"
    IDENTITY_DOCUMENT = "identity_document"
    LOCATION = "location"
    FINANCIAL = "financial"
    HEALTH = "health"
    USER_DEFINED = "user_defined"
    POTENTIAL_IDENTIFIER_SIGNAL = "potential_identifier_signal"


class DetectionMethod(StrEnum):
    """Deterministic detection methods used by D4.1."""

    COLUMN_NAME_PATTERN = "column_name_pattern"
    VALUE_REGEX = "value_regex"
    D2_PROFILE_SIGNAL = "d2_profile_signal"
    CUSTOM_RULE = "custom_rule"
    USER_DECLARATION = "user_declaration"


class PrivacyClassification(StrEnum):
    """Three-level privacy classification required by D4.2."""

    NO_INDICATOR_DETECTED = "no_indicator_detected"
    POTENTIALLY_SENSITIVE = "potentially_sensitive"
    USER_CONFIRMED_SENSITIVE = "user_confirmed_sensitive"


class OverrideAction(StrEnum):
    """Supported user privacy classification override actions."""

    MARK_NON_SENSITIVE = "mark_non_sensitive"
    DECLARE_SENSITIVE = "declare_sensitive"
    CONFIRM_SENSITIVE = "confirm_sensitive"


class SanitizationMethod(StrEnum):
    """Supported D4.3 sanitization transformations."""

    COLUMN_ALIASING = "column_aliasing"
    VALUE_SUPPRESSION = "value_suppression"
    TYPE_SUBSTITUTION = "type_substitution"
    AGGREGATION = "aggregation"
    GENERALIZATION = "generalization"
    EXCLUSION = "exclusion"
    NONE = "none"


class ContextLevel(StrEnum):
    """Adaptive LLM context exposure level (metadata-only by default)."""

    METADATA_ONLY = "metadata_only"
    METADATA_WITH_SANITIZED_SAMPLES = "metadata_with_sanitized_samples"


class DestinationKind(StrEnum):
    """LLM destination kinds evaluated by D4.4 MVP local-only policy."""

    LOCAL_LLM = "local_llm"
    EXTERNAL_LLM = "external_llm"


class ValidationOutcome(StrEnum):
    """Final D4.5 context release validation result."""

    APPROVED = "approved"
    BLOCKED = "blocked"


class SensitiveFinding(BaseModel):
    """One privacy-safe detection finding for a dataset column (zero raw values)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    column_name: str = Field(min_length=1, max_length=256)
    category: SensitiveCategory
    method: DetectionMethod
    evidence: str = Field(min_length=1, max_length=512)
    uncertain: bool = False
    uncertainty_reason: str | None = Field(default=None, max_length=256)
    high_confidence_value_match: bool = False
    match_count: int = Field(default=0, ge=0)
    sampled_rows_checked: int = Field(default=0, ge=0)


class DetectionReport(BaseModel):
    """Full D4.1 deterministic detection report bound to an exact dataset version."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_reference: DatasetReference
    profile_id: str = Field(min_length=3, max_length=128)
    scanned_rows: int = Field(ge=0)
    findings: tuple[SensitiveFinding, ...] = ()
    limitations: tuple[str, ...] = (
        "Detection uses deterministic heuristics and cannot guarantee complete PII coverage.",
    )
    detected_at: UtcDatetime = Field(default_factory=utc_now)


class UserOverrideRequest(BaseModel):
    """User request to confirm, declare, or override a column's privacy classification."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    column_name: str = Field(min_length=1, max_length=256)
    action: OverrideAction
    reason: str | None = Field(default=None, max_length=512)
    actor: str = Field(default="user", min_length=1, max_length=64)


class UserOverrideRecord(BaseModel):
    """Persisted auditable user override record."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    column_name: str = Field(min_length=1, max_length=256)
    action: OverrideAction
    reason: str | None = Field(default=None, max_length=512)
    actor: str = Field(min_length=1, max_length=64)
    recorded_at: UtcDatetime = Field(default_factory=utc_now)


class ColumnPrivacyClassification(BaseModel):
    """D4.2 classification keeping system findings distinct from user overrides."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    column_name: str = Field(min_length=1, max_length=256)
    system_classification: PrivacyClassification
    effective_classification: PrivacyClassification
    findings: tuple[SensitiveFinding, ...] = ()
    override: UserOverrideRecord | None = None
    mandatory_value_protection_active: bool = False
    is_target_column: bool = False


class ProtectedAliasMapping(BaseModel):
    """Protected local-only original-to-alias mapping (NEVER sent to LLM)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mapping_id: str = Field(min_length=3, max_length=128)
    dataset_id: str = Field(min_length=2, max_length=128)
    dataset_version: str = Field(min_length=2, max_length=128)
    fingerprint_sha256: str | None = None
    policy_version: str = Field(min_length=1, max_length=32)
    original_to_alias: Mapping[str, str]
    alias_to_original: Mapping[str, str]
    created_at: UtcDatetime = Field(default_factory=utc_now)


class ProtectedMappingReference(BaseModel):
    """Safe reference to a locally persisted protected mapping (no mapping contents)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mapping_id: str = Field(min_length=3, max_length=128)
    dataset_id: str = Field(min_length=2, max_length=128)
    dataset_version: str = Field(min_length=2, max_length=128)
    storage_locator: str = Field(min_length=1, max_length=256)

    @field_validator("storage_locator")
    @classmethod
    def _validate_locator(cls, value: str) -> str:
        return validate_safe_logical_locator(value)


class SanitizedColumnContext(BaseModel):
    """Minimized, sanitized metadata for one column in LLM context."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    column_alias: str = Field(min_length=1, max_length=64)
    role: str = Field(min_length=1, max_length=32)
    logical_type: LogicalColumnType
    missing_pct: float = Field(ge=0.0, le=100.0)
    unique_count: int = Field(ge=0)
    privacy_classification: PrivacyClassification
    sanitization_methods: tuple[SanitizationMethod, ...] = Field(min_length=1)
    aggregate_summary: Mapping[str, Any] = Field(default_factory=dict)
    excluded_from_context: bool = False


class SanitizedContextPayload(BaseModel):
    """Sanitized dataset-derived payload safe for approved local LLM reasoning."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="d4.sanitized_context", producer="D4")
    )
    dataset_reference: DatasetReference
    profile_id: str = Field(min_length=3, max_length=128)
    policy_version: str = Field(min_length=1, max_length=32)
    context_level: ContextLevel
    sample_justification: str | None = Field(default=None, max_length=256)
    row_count: int = Field(ge=1)
    column_count: int = Field(ge=1)
    target_alias: str = Field(min_length=1, max_length=64)
    accuracy_summary: Mapping[str, AccuracyLabel] = Field(default_factory=dict)
    columns: tuple[SanitizedColumnContext, ...] = Field(min_length=1)
    sanitized_warnings: tuple[str, ...] = ()
    sanitized_samples: tuple[Mapping[str, Any], ...] = ()
    created_at: UtcDatetime = Field(default_factory=utc_now)


class DestinationPolicyDecision(BaseModel):
    """D4.4 destination authorization decision (MVP permits loopback local LLM only)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    destination_kind: DestinationKind
    endpoint: str = Field(min_length=1, max_length=256)
    allowed: bool
    policy_version: str = Field(min_length=1, max_length=32)
    reason: str = Field(min_length=1, max_length=512)
    external_fallback_permitted: bool = False


class PrivacyValidationResult(BaseModel):
    """D4.5 fail-closed pre-release validation outcome."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    outcome: ValidationOutcome
    passed: bool
    checks_passed: tuple[str, ...] = ()
    failure_reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    validated_at: UtcDatetime = Field(default_factory=utc_now)


class PrivacyAuditRecord(BaseModel):
    """Privacy-safe audit record stored locally with zero raw values or alias mappings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="d4.privacy_audit", producer="D4")
    )
    audit_id: str = Field(min_length=3, max_length=128)
    dataset_reference: DatasetReference
    policy_version: str = Field(min_length=1, max_length=32)
    detection_categories: tuple[SensitiveCategory, ...] = ()
    detection_methods: tuple[DetectionMethod, ...] = ()
    override_count: int = Field(ge=0)
    sanitization_methods: tuple[SanitizationMethod, ...] = ()
    destination_kind: DestinationKind
    destination_allowed: bool
    validation_outcome: ValidationOutcome
    failure_reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    recorded_at: UtcDatetime = Field(default_factory=utc_now)


class PrivacyAssessment(BaseModel):
    """Authoritative D4 privacy assessment, sanitized context, and F3 decision bridge."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="d4.privacy_assessment", producer="D4")
    )
    decision_id: str = Field(min_length=3, max_length=128)
    run_id: RunId | None = None
    dataset_reference: DatasetReference
    policy_version: str = Field(min_length=1, max_length=32)
    local_ml_authorized: bool = True
    llm_context_release_authorized: bool
    detection_report: DetectionReport
    classifications: tuple[ColumnPrivacyClassification, ...]
    destination_decision: DestinationPolicyDecision
    validation: PrivacyValidationResult
    mapping_reference: ProtectedMappingReference | None = None
    sanitized_context: SanitizedContextPayload | None = None
    sanitized_context_ref: str | None = None
    audit_record: PrivacyAuditRecord
    decided_at: UtcDatetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _validate_release_invariants(self) -> PrivacyAssessment:
        if self.llm_context_release_authorized:
            if not self.validation.passed or self.validation.outcome != ValidationOutcome.APPROVED:
                raise ValueError("Authorized privacy assessment requires passed validation")
            if not self.destination_decision.allowed:
                raise ValueError("Authorized privacy assessment requires allowed destination")
            if self.sanitized_context is None or self.mapping_reference is None:
                raise ValueError(
                    "Authorized privacy assessment requires sanitized_context and mapping_reference"
                )
        return self

    def to_f3_decision_reference(self) -> PrivacyDecisionReference:
        """Convert this D4 assessment into an F3-owned PrivacyDecisionReference for F2."""
        if not self.llm_context_release_authorized:
            status = PrivacyDecisionStatus.DENIED
        elif any(
            c.effective_classification != PrivacyClassification.NO_INDICATOR_DETECTED
            or any(m != SanitizationMethod.NONE for m in self._methods_for(c.column_name))
            for c in self.classifications
        ):
            status = PrivacyDecisionStatus.REDACTED_APPROVED
        else:
            status = PrivacyDecisionStatus.APPROVED

        return PrivacyDecisionReference(
            decision_id=self.decision_id,
            status=status,
            policy_version=self.policy_version,
            dataset_version=self.dataset_reference.dataset_version,
            decided_at=self.decided_at,
            sanitized_context_ref=self.sanitized_context_ref,
        )

    def _methods_for(self, column_name: str) -> tuple[SanitizationMethod, ...]:
        if self.sanitized_context is None or self.mapping_reference is None:
            return ()
        return (SanitizationMethod.COLUMN_ALIASING,)
