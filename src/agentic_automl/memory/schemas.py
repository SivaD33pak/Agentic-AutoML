"""E1 Typed schemas for SQLite experiment history, metrics, artifacts, and privacy safety."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agentic_automl.contracts import (
    ArtifactId,
    ArtifactKind,
    ArtifactReference,
    CandidateId,
    ChecksumInfo,
    ContractMetadata,
    CorrelationId,
    ExperimentId,
    PlanId,
    RequestId,
    RunId,
    UtcDatetime,
    utc_now,
)
from agentic_automl.contracts.metadata import (
    contains_secret_or_unsafe_text,
    is_sensitive_key,
    validate_safe_logical_locator,
)
from agentic_automl.data import DatasetProfile, LogicalColumnType

# Kept aligned with agents.orchestration_schemas.RunState without creating a circular import.
VALID_A1_RUN_STATES: frozenset[str] = frozenset(
    {
        "INITIALIZED",
        "VALIDATING_INPUT",
        "PROFILING",
        "ANALYZING_TASK",
        "PRIVACY_ASSESSMENT",
        "PLANNING",
        "SELECTING_CANDIDATES",
        "EXECUTING_CANDIDATES",
        "EVALUATING",
        "REPLANNING",
        "REPORTING",
        "CANCELLING",
        "COMPLETED",
        "COMPLETED_WITH_WARNINGS",
        "FAILED",
        "CANCELLED",
        "TIMED_OUT",
    }
)

_FORBIDDEN_MEMORY_MARKERS = (
    "alias_to_original",
    "original_to_alias",
    "raw_rows",
    "raw_records",
    "dataset_rows",
    "protected_mapping",
)
_PII_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PII_SSN_RE = re.compile(r"(?<![.\d-])\d{3}-\d{2}-\d{4}(?![.\d-])")
_PII_CARD_RE = re.compile(r"(?<![.\d])(?:\d{4}[-\s]?){3}\d{4}(?![.\d])")

_NUMERICAL_TYPES = frozenset(
    {LogicalColumnType.INTEGER, LogicalColumnType.FLOAT, LogicalColumnType.BOOLEAN}
)


def assert_memory_safe_text(value: str, *, field_name: str) -> str:
    """Reject secrets, tracebacks, protected mapping contents, and obvious raw PII."""
    reason = contains_secret_or_unsafe_text(value)
    if reason is not None:
        raise ValueError(f"{field_name} contains unsafe text ({reason})")
    lowered = value.lower()
    for marker in _FORBIDDEN_MEMORY_MARKERS:
        if marker in lowered:
            raise ValueError(f"{field_name} must not contain protected mapping or raw-row markers")
    if _PII_EMAIL_RE.search(value) or _PII_SSN_RE.search(value) or _PII_CARD_RE.search(value):
        raise ValueError(f"{field_name} must not persist raw PII values")
    return value


def assert_memory_safe_mapping(mapping: Mapping[str, Any], *, field_name: str) -> dict[str, Any]:
    """Recursively verify a dict/JSON payload contains no secrets, raw rows, or alias maps."""
    cleaned: dict[str, Any] = {}
    for raw_k, raw_v in mapping.items():
        key = str(raw_k)
        key_lower = key.strip().lower()
        if is_sensitive_key(key) or any(m in key_lower for m in _FORBIDDEN_MEMORY_MARKERS):
            raise ValueError(f"{field_name} contains forbidden sensitive key '{key}'")
        if isinstance(raw_v, str):
            assert_memory_safe_text(raw_v, field_name=f"{field_name}.{key}")
            cleaned[key] = raw_v
        elif isinstance(raw_v, Mapping):
            cleaned[key] = assert_memory_safe_mapping(raw_v, field_name=f"{field_name}.{key}")
        elif isinstance(raw_v, (list, tuple)):
            items: list[Any] = []
            for idx, item in enumerate(raw_v):
                if isinstance(item, str):
                    assert_memory_safe_text(item, field_name=f"{field_name}.{key}[{idx}]")
                    items.append(item)
                elif isinstance(item, Mapping):
                    items.append(
                        assert_memory_safe_mapping(item, field_name=f"{field_name}.{key}[{idx}]")
                    )
                else:
                    items.append(item)
            cleaned[key] = items
        else:
            cleaned[key] = raw_v
    return cleaned


class MemoryPrivacyScope(StrEnum):
    """Privacy visibility scope for E1 experiment records (private by default)."""

    PRIVATE = "private"
    SHARED_SANITIZED = "shared_sanitized"


class MemoryAccessContext(BaseModel):
    """Caller identity and D4-authorized local sharing permissions for E1/E2 queries."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    user_id: str = Field(default="default_user", min_length=1, max_length=128)
    project_id: str = Field(default="default_project", min_length=1, max_length=128)
    allow_shared: bool = False
    permitted_shared_users: tuple[str, ...] = ()
    permitted_shared_projects: tuple[str, ...] = ()


class SafeDatasetDescriptor(BaseModel):
    """Privacy-safe D1/D2 dataset descriptor persisted in E1 (zero raw rows)."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    dataset_id: str = Field(min_length=2, max_length=128)
    dataset_version: str = Field(min_length=1, max_length=64)
    fingerprint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    profile_id: str | None = Field(default=None, max_length=128)
    profile_version: str | None = Field(default=None, max_length=32)
    row_count: int = Field(ge=1)
    column_count: int = Field(ge=1)
    numerical_count: int = Field(ge=0)
    categorical_count: int = Field(ge=0)
    overall_missing_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    max_categorical_cardinality: int = Field(default=0, ge=0)
    is_imbalanced: bool = False
    imbalance_ratio: float | None = Field(default=None, ge=1.0)
    class_count: int | None = Field(default=None, ge=1)
    sampling_applied: bool = False
    profiled_at: UtcDatetime | None = None

    @classmethod
    def from_dataset_profile(cls, profile: DatasetProfile) -> SafeDatasetDescriptor:
        """Build a privacy-safe E1 descriptor strictly from D2 DatasetProfile metadata."""
        target = profile.confirmed_target_column
        num_cnt = 0
        cat_cnt = 0
        max_card = 0
        for col in profile.columns:
            if col.column_name == target:
                continue
            if col.logical_type in _NUMERICAL_TYPES:
                num_cnt += 1
            else:
                cat_cnt += 1
            if col.unique_count > max_card and col.logical_type not in _NUMERICAL_TYPES:
                max_card = col.unique_count

        is_imb = False
        imb_ratio = None
        cls_cnt = None
        if profile.target_profile is not None:
            is_imb = profile.target_profile.is_imbalanced
            imb_ratio = profile.target_profile.imbalance_ratio
            if profile.target_profile.class_counts:
                cls_cnt = len(profile.target_profile.class_counts)

        return cls(
            dataset_id=profile.dataset_reference.dataset_id,
            dataset_version=profile.dataset_reference.dataset_version,
            fingerprint_sha256=profile.dataset_reference.fingerprint_sha256,
            profile_id=profile.profile_id,
            profile_version=profile.profiler_version,
            row_count=profile.row_count,
            column_count=profile.column_count,
            numerical_count=num_cnt,
            categorical_count=cat_cnt,
            overall_missing_pct=profile.missingness.overall_missing_pct,
            max_categorical_cardinality=max_card,
            is_imbalanced=is_imb,
            imbalance_ratio=imb_ratio,
            class_count=cls_cnt,
            sampling_applied=profile.sampling_parameters is not None,
            profiled_at=profile.profiled_at,
        )


class EvaluationStage(StrEnum):
    """Explicit evaluation stage separating pre-selection evidence from FINAL_TEST."""

    TRAINING = "training"
    VALIDATION = "validation"
    CROSS_VALIDATION = "cross_validation"
    FINAL_TEST = "final_test"


class MetricQualityFlag(StrEnum):
    """Quality/validity flags preserved alongside contextual metrics."""

    VALID = "valid"
    ESTIMATED = "estimated"
    POOR_PERFORMANCE = "poor_performance"
    INVALID_PREDICTIONS = "invalid_predictions"
    INCOMPLETE = "incomplete"


class ExperimentMetricRecord(BaseModel):
    """Contextual metric persisted in E1 (unqualified scalars are strictly rejected)."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    metric_id: str = Field(min_length=3, max_length=128)
    run_id: RunId
    trial_id: str | None = Field(default=None, min_length=3, max_length=128)
    experiment_id: ExperimentId | None = None
    candidate_id: CandidateId | None = None
    config_id: str | None = Field(default=None, min_length=3, max_length=128)
    dataset_id: str = Field(min_length=2, max_length=128)
    dataset_version: str = Field(min_length=1, max_length=64)
    metric_name: str = Field(min_length=1, max_length=64)
    metric_value: float
    direction: str = Field(pattern=r"^(maximize|minimize)$")
    evaluation_stage: EvaluationStage
    split_identity: str = Field(min_length=1, max_length=128)
    evaluation_protocol: str = Field(min_length=1, max_length=64)
    quality_flag: MetricQualityFlag = MetricQualityFlag.VALID
    is_primary: bool = True
    estimator_id: str | None = Field(default=None, max_length=64)
    pipeline_config_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    recorded_at: UtcDatetime = Field(default_factory=utc_now)

    @field_validator("metric_value")
    @classmethod
    def _validate_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("metric_value must be finite (NaN/Inf rejected)")
        return float(value)


class FailureCategory(StrEnum):
    """Approved E1/E2 experiment failure taxonomy."""

    PREPROCESSING = "preprocessing"
    DATA_COMPATIBILITY = "data_compatibility"
    DEPENDENCY_MODEL_COMPATIBILITY = "dependency_model_compatibility"
    EXECUTION = "execution"
    OPTIMISATION = "optimisation"
    EVALUATION = "evaluation"
    PERFORMANCE = "performance"
    RELIABILITY = "reliability"
    RESOURCE = "resource"
    SECURITY_VALIDATION = "security_validation"
    CANCELLED = "cancelled"
    OTHER = "other"


class ExperimentFailureRecord(BaseModel):
    """Safe, concise failure diagnostic persisted in E1 (no raw data or secrets)."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    failure_id: str = Field(min_length=3, max_length=128)
    run_id: RunId
    trial_id: str | None = Field(default=None, min_length=3, max_length=128)
    candidate_id: CandidateId | None = None
    failure_category: FailureCategory
    error_code: str | None = Field(default=None, max_length=64)
    estimator_id: str | None = Field(default=None, max_length=64)
    diagnostic_summary: str = Field(min_length=3, max_length=512)
    recoverable: bool = False
    recorded_at: UtcDatetime = Field(default_factory=utc_now)

    @field_validator("diagnostic_summary")
    @classmethod
    def _validate_safe_summary(cls, value: str) -> str:
        return assert_memory_safe_text(value, field_name="diagnostic_summary")


class MeasuredResourceRecord(BaseModel):
    """Measured resource observations with explicit units (missing values remain None)."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    resource_id: str = Field(min_length=3, max_length=128)
    run_id: RunId
    trial_id: str | None = Field(default=None, min_length=3, max_length=128)
    candidate_id: CandidateId | None = None
    duration_seconds: float | None = Field(default=None, ge=0.0)
    duration_unit: str | None = Field(default=None, max_length=16)
    cpu_seconds: float | None = Field(default=None, ge=0.0)
    peak_memory_mb: float | None = Field(default=None, ge=0.0)
    memory_unit: str | None = Field(default=None, max_length=16)
    llm_calls: int | None = Field(default=None, ge=0)
    llm_tokens: int | None = Field(default=None, ge=0)
    measurement_context: str = Field(default="observed_local", min_length=2, max_length=64)
    recorded_at: UtcDatetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _validate_units(self) -> MeasuredResourceRecord:
        if self.duration_seconds is not None and self.duration_unit is None:
            object.__setattr__(self, "duration_unit", "seconds")
        if self.peak_memory_mb is not None and self.memory_unit is None:
            object.__setattr__(self, "memory_unit", "MB")
        return self


class ArtifactAvailabilityState(StrEnum):
    """Explicit verification/availability state for externally stored S3/M5 artifacts."""

    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    VERIFICATION_FAILED = "verification_failed"
    UNKNOWN = "unknown"


class ExperimentArtifactRecord(BaseModel):
    """Controlled F3/S3 artifact reference stored in E1 (never raw host paths or binaries)."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    artifact_id: ArtifactId
    run_id: RunId
    experiment_id: ExperimentId | None = None
    candidate_id: CandidateId | None = None
    kind: ArtifactKind
    logical_name: str = Field(min_length=1, max_length=128)
    artifact_version: str = Field(default="1.0", max_length=64)
    logical_locator: str | None = Field(default=None, max_length=256)
    checksum_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    availability_state: ArtifactAvailabilityState = ArtifactAvailabilityState.AVAILABLE
    extra_metadata: dict[str, Any] = Field(default_factory=dict)
    recorded_at: UtcDatetime = Field(default_factory=utc_now)

    @field_validator("logical_locator")
    @classmethod
    def _validate_locator(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_safe_logical_locator(value)

    @field_validator("extra_metadata")
    @classmethod
    def _validate_meta(cls, value: dict[str, Any]) -> dict[str, Any]:
        return assert_memory_safe_mapping(value, field_name="artifact.extra_metadata")

    @classmethod
    def from_f3_reference(
        cls,
        ref: ArtifactReference,
        *,
        run_id: RunId,
        availability_state: ArtifactAvailabilityState = ArtifactAvailabilityState.AVAILABLE,
    ) -> ExperimentArtifactRecord:
        """Convert an F3 ArtifactReference into an E1 persistence record."""
        return cls(
            artifact_id=ref.artifact_id,
            run_id=run_id,
            experiment_id=ref.experiment_id,
            candidate_id=ref.candidate_id,
            kind=ref.kind,
            logical_name=ref.logical_name,
            artifact_version=ref.artifact_version,
            logical_locator=ref.logical_locator,
            checksum_sha256=ref.checksum.digest if ref.checksum is not None else None,
            availability_state=availability_state,
            extra_metadata=dict(ref.extra_metadata),
        )

    def to_f3_reference(self) -> ArtifactReference:
        """Convert back to an F3 ArtifactReference."""
        return ArtifactReference(
            artifact_id=self.artifact_id,
            kind=self.kind,
            logical_name=self.logical_name,
            artifact_version=self.artifact_version,
            run_id=self.run_id,
            experiment_id=self.experiment_id,
            candidate_id=self.candidate_id,
            checksum=(
                ChecksumInfo(digest=self.checksum_sha256)
                if self.checksum_sha256 is not None
                else None
            ),
            logical_locator=self.logical_locator,
            extra_metadata=dict(self.extra_metadata),
        )


class ExperimentConfigRecord(BaseModel):
    """Reproducibility configuration snapshot (never fabricates missing seeds or versions)."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    config_id: str = Field(min_length=3, max_length=128)
    run_id: RunId
    config_kind: str = Field(min_length=2, max_length=64)
    config_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    random_seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    environment_versions: dict[str, str] = Field(default_factory=dict)
    service_versions: dict[str, str] = Field(default_factory=dict)
    budget_snapshot: dict[str, Any] = Field(default_factory=dict)
    payload: dict[str, Any] = Field(default_factory=dict)
    recorded_at: UtcDatetime = Field(default_factory=utc_now)

    @field_validator("budget_snapshot", "payload")
    @classmethod
    def _validate_dicts(cls, value: dict[str, Any]) -> dict[str, Any]:
        return assert_memory_safe_mapping(value, field_name="config")


class ExperimentPlanRecord(BaseModel):
    """Persisted A2 plan revision and candidate strategy lineage."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    plan_id: PlanId
    run_id: RunId
    plan_version: int = Field(default=1, ge=1)
    parent_plan_id: PlanId | None = None
    model_family: str = Field(min_length=2, max_length=64)
    estimator_id: str = Field(min_length=2, max_length=64)
    preprocessing_steps: tuple[str, ...] = ()
    feature_selector_id: str | None = Field(default=None, max_length=64)
    primary_metric: str = Field(min_length=1, max_length=64)
    validation_protocol: str = Field(min_length=1, max_length=64)
    generation_source: str = Field(default="llm", pattern=r"^(llm|deterministic|corrected)$")
    rationale: str = Field(min_length=3, max_length=2000)
    plan_snapshot: dict[str, Any] = Field(default_factory=dict)
    created_at: UtcDatetime = Field(default_factory=utc_now)

    @field_validator("rationale")
    @classmethod
    def _validate_rationale(cls, value: str) -> str:
        return assert_memory_safe_text(value, field_name="plan.rationale")

    @field_validator("plan_snapshot")
    @classmethod
    def _validate_snapshot(cls, value: dict[str, Any]) -> dict[str, Any]:
        return assert_memory_safe_mapping(value, field_name="plan_snapshot")


class ExperimentTrialRecord(BaseModel):
    """Persisted candidate/trial execution lineage record."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    trial_record_id: str = Field(min_length=3, max_length=128)
    run_id: RunId
    experiment_id: ExperimentId
    candidate_id: CandidateId
    plan_id: PlanId | None = None
    config_id: str | None = Field(default=None, max_length=128)
    trial_number: int | None = Field(default=None, ge=0)
    is_baseline: bool = False
    estimator_id: str = Field(min_length=2, max_length=64)
    model_family: str | None = Field(default=None, max_length=64)
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    preprocessing_steps: tuple[str, ...] = ()
    pipeline_spec_version: str | None = Field(default=None, max_length=32)
    pipeline_config_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    status: str = Field(min_length=2, max_length=64)
    created_at: UtcDatetime = Field(default_factory=utc_now)

    @field_validator("hyperparameters")
    @classmethod
    def _validate_hparams(cls, value: dict[str, Any]) -> dict[str, Any]:
        return assert_memory_safe_mapping(value, field_name="hyperparameters")


class ExperimentEventRecord(BaseModel):
    """Idempotent lifecycle event stored in E1 (A1 retains state authority)."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    event_id: str = Field(min_length=3, max_length=128)
    idempotency_key: str = Field(min_length=3, max_length=192)
    run_id: RunId
    correlation_id: CorrelationId
    event_type: str = Field(min_length=3, max_length=128)
    category: str = Field(min_length=2, max_length=32)
    producer: str = Field(min_length=1, max_length=64)
    candidate_id: CandidateId | None = None
    plan_id: PlanId | None = None
    experiment_id: ExperimentId | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    occurred_at: UtcDatetime = Field(default_factory=utc_now)

    @field_validator("payload")
    @classmethod
    def _validate_payload(cls, value: dict[str, Any]) -> dict[str, Any]:
        return assert_memory_safe_mapping(value, field_name="event.payload")


class ExperimentRunRecord(BaseModel):
    """Top-level E1 experiment run record aligned with A1 lifecycle & D1/D4 controls."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="e1.experiment_run", producer="E1")
    )
    run_id: RunId
    correlation_id: CorrelationId
    request_id: RequestId
    task_type: str = Field(min_length=2, max_length=64)
    objective_sanitized: str = Field(min_length=1, max_length=1000)
    primary_metric: str | None = Field(default=None, max_length=64)
    validation_protocol: str | None = Field(default=None, max_length=64)
    lifecycle_status: str
    dataset_descriptor: SafeDatasetDescriptor
    dataset_reference_available: bool = True
    privacy_scope: MemoryPrivacyScope = MemoryPrivacyScope.PRIVATE
    owner_user_id: str = Field(default="default_user", min_length=1, max_length=128)
    project_id: str = Field(default="default_project", min_length=1, max_length=128)
    d4_sanitized: bool = False
    d4_sharing_permitted: bool = False
    privacy_decision_id: str | None = Field(default=None, max_length=128)
    selected_candidate_id: CandidateId | None = None
    selected_experiment_id: ExperimentId | None = None
    started_at: UtcDatetime = Field(default_factory=utc_now)
    finished_at: UtcDatetime | None = None
    updated_at: UtcDatetime = Field(default_factory=utc_now)

    @field_validator("lifecycle_status")
    @classmethod
    def _validate_lifecycle_status(cls, value: str) -> str:
        if value not in VALID_A1_RUN_STATES:
            raise ValueError(
                f"lifecycle_status '{value}' must match an authoritative A1 RunState"
            )
        return value

    @field_validator("objective_sanitized")
    @classmethod
    def _validate_objective(cls, value: str) -> str:
        return assert_memory_safe_text(value, field_name="objective_sanitized")


class InfluenceDecision(StrEnum):
    """Auditable E3.4 decision explaining how an experience item affected planning."""

    ACCEPTED = "accepted"
    ADAPTED = "adapted"
    DOWN_WEIGHTED = "down_weighted"
    IGNORED = "ignored"


class ExperienceInfluenceRecord(BaseModel):
    """Auditable E3.4 trace linking experience items to plan/candidate versions."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    trace_id: str = Field(min_length=3, max_length=128)
    run_id: RunId
    plan_id: PlanId | None = None
    candidate_id: CandidateId | None = None
    experience_id: str = Field(min_length=3, max_length=128)
    source_experiment_ids: tuple[str, ...] = ()
    target_component: str = Field(pattern=r"^(E3|A2|A3|A4)$")
    decision: InfluenceDecision
    influence_level: str = Field(pattern=r"^(strong|cautious|ignore)$")
    reason: str = Field(min_length=3, max_length=512)
    ablation_memory_disabled: bool = False
    recorded_at: UtcDatetime = Field(default_factory=utc_now)

    @field_validator("reason")
    @classmethod
    def _validate_reason(cls, value: str) -> str:
        return assert_memory_safe_text(value, field_name="influence.reason")


class IntegrityCheckReport(BaseModel):
    """Outcome of E1 SQLite schema/FK/integrity verification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    schema_version: int = Field(ge=0)
    sqlite_integrity_ok: bool
    foreign_key_violations: int = Field(ge=0)
    details: tuple[str, ...] = ()
    checked_at: UtcDatetime = Field(default_factory=utc_now)


class RunLineageBundle(BaseModel):
    """Complete typed E1 history bundle for one run (consumed by E2 & S1)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run: ExperimentRunRecord
    plans: tuple[ExperimentPlanRecord, ...] = ()
    trials: tuple[ExperimentTrialRecord, ...] = ()
    metrics: tuple[ExperimentMetricRecord, ...] = ()
    failures: tuple[ExperimentFailureRecord, ...] = ()
    resources: tuple[MeasuredResourceRecord, ...] = ()
    configs: tuple[ExperimentConfigRecord, ...] = ()
    events: tuple[ExperimentEventRecord, ...] = ()
    artifacts: tuple[ExperimentArtifactRecord, ...] = ()
    influence_traces: tuple[ExperienceInfluenceRecord, ...] = ()


class PagedRunsResult(BaseModel):
    """Bounded paginated run query response for S1/E2."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    runs: tuple[ExperimentRunRecord, ...] = ()
    total_count: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
    has_more: bool = False
