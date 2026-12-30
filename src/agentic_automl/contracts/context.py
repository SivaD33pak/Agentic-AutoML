"""Immutable RunContext, snapshots, and A1-coordinated progression helpers (F3.2)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from agentic_automl.contracts.artifact_reference import ArtifactReference
from agentic_automl.contracts.identifiers import (
    CandidateId,
    CorrelationId,
    ExperimentId,
    PlanId,
    RequestId,
    RunId,
    SnapshotId,
    TaskId,
)
from agentic_automl.contracts.metadata import (
    CURRENT_CONTRACT_VERSION,
    ContractMetadata,
    ContractValidationError,
    SafeMetadataMap,
    SafeStringMap,
    UtcDatetime,
    contains_secret_or_unsafe_text,
    empty_safe_mapping,
    ensure_utc_datetime,
    is_unrestricted_filesystem_path,
    utc_now,
    validate_producer_name,
    validate_safe_logical_locator,
)

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_IMMUTABLE_IDENTITY_FIELDS = frozenset({"run_id", "correlation_id", "request_id", "created_at"})


def _validate_safe_reference_text(value: str, *, field_name: str) -> str:
    unsafe_reason = contains_secret_or_unsafe_text(value)
    if unsafe_reason is not None:
        raise ValueError(f"{field_name} is unsafe ({unsafe_reason})")
    if is_unrestricted_filesystem_path(value):
        raise ValueError(f"{field_name} must not expose an unrestricted filesystem path")
    return value


class PrivacyDecisionStatus(StrEnum):
    """High-level privacy decision states referenced from D4 (F3 carries reference only)."""

    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    REDACTED_APPROVED = "redacted_approved"


class PrivacyDecisionReference(BaseModel):
    """Safe reference to an authoritative D4 privacy decision (D4 owns privacy policy)."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    decision_id: str = Field(min_length=3, max_length=128)
    status: PrivacyDecisionStatus
    policy_version: str | None = None
    dataset_version: str | None = None
    decided_at: UtcDatetime | None = None
    sanitized_context_ref: str | None = None

    @field_validator("decision_id")
    @classmethod
    def _validate_decision_id(cls, value: str) -> str:
        if not _SAFE_TOKEN_RE.fullmatch(value):
            raise ValueError("decision_id must match [A-Za-z0-9][A-Za-z0-9._-]{0,127}")
        return value

    @field_validator("policy_version", "dataset_version")
    @classmethod
    def _validate_versions(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_safe_reference_text(value, field_name="privacy reference version")

    @field_validator("sanitized_context_ref")
    @classmethod
    def _validate_sanitized_context_ref(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_safe_logical_locator(value)


class DatasetReference(BaseModel):
    """Safe dataset version reference and minimized summary (no raw rows or local paths)."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    dataset_id: str = Field(min_length=1, max_length=128)
    dataset_version: str = Field(min_length=1, max_length=128)
    fingerprint_sha256: str | None = None
    profile_reference: str | None = None
    row_count: int | None = Field(default=None, ge=0)
    column_count: int | None = Field(default=None, ge=0)

    @field_validator("dataset_id", "dataset_version")
    @classmethod
    def _validate_dataset_tokens(cls, value: str) -> str:
        _validate_safe_reference_text(value, field_name="dataset reference")
        if "/" in value or "\\" in value or ".." in value:
            raise ValueError("dataset_id and dataset_version must not contain path separators")
        return value

    @field_validator("fingerprint_sha256", mode="before")
    @classmethod
    def _normalize_fingerprint(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("fingerprint_sha256")
    @classmethod
    def _validate_fingerprint(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _SHA256_HEX_RE.fullmatch(value):
            raise ValueError("fingerprint_sha256 must be a 64-character SHA-256 hex digest")
        return value

    @field_validator("profile_reference")
    @classmethod
    def _validate_profile_reference(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_safe_reference_text(value, field_name="profile_reference")


class ConfigReference(BaseModel):
    """Configuration identity/version reference supplied from F1 without secret values."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    config_version: str = Field(min_length=1, max_length=64)
    config_hash: str | None = None
    environment: str | None = None

    @field_validator("config_version", "config_hash", "environment")
    @classmethod
    def _validate_config_fields(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_safe_reference_text(value, field_name="config reference")


class BudgetReference(BaseModel):
    """Execution-budget reference carried across workflow boundaries (A1 retains authority)."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    budget_id: str = Field(min_length=1, max_length=128)
    deadline_at: UtcDatetime | None = None
    timeout_seconds: float | None = Field(default=None, gt=0)
    max_candidates: int | None = Field(default=None, ge=1)
    max_trials: int | None = Field(default=None, ge=1)

    @field_validator("budget_id")
    @classmethod
    def _validate_budget_id(cls, value: str) -> str:
        if not _SAFE_TOKEN_RE.fullmatch(value):
            raise ValueError("budget_id must match [A-Za-z0-9][A-Za-z0-9._-]{0,127}")
        return value


def _default_contract_versions() -> Mapping[str, str]:
    return MappingProxyType({"f3": CURRENT_CONTRACT_VERSION})


class RunContext(BaseModel):
    """Deeply immutable shared workflow execution context (F3.2)."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="f3.run_context")
    )
    run_id: RunId
    correlation_id: CorrelationId
    request_id: RequestId | None = None
    task_id: TaskId | None = None
    objective_reference: str | None = Field(default=None, min_length=1, max_length=512)
    task_type: str | None = Field(default=None, min_length=1, max_length=64)
    dataset_reference: DatasetReference | None = None
    config_reference: ConfigReference | None = None
    contract_versions: SafeStringMap = Field(default_factory=_default_contract_versions)
    random_seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    budget_reference: BudgetReference | None = None
    privacy_decision: PrivacyDecisionReference | None = None
    active_plan_id: PlanId | None = None
    active_candidate_id: CandidateId | None = None
    active_experiment_id: ExperimentId | None = None
    artifact_references: tuple[ArtifactReference, ...] = ()
    workflow_stage: str | None = Field(default=None, min_length=1, max_length=64)
    execution_summary: SafeMetadataMap = Field(default_factory=empty_safe_mapping)
    created_at: UtcDatetime = Field(default_factory=utc_now)
    updated_at: UtcDatetime = Field(default_factory=utc_now)

    @field_validator("objective_reference")
    @classmethod
    def _validate_objective_reference(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_safe_reference_text(value, field_name="objective_reference")

    @field_validator("task_type", "workflow_stage")
    @classmethod
    def _validate_short_labels(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_safe_reference_text(value, field_name="context label")

    @model_validator(mode="after")
    def _validate_invariants(self) -> RunContext:
        if self.metadata.schema_name != "f3.run_context":
            raise ValueError("RunContext metadata.schema_name must be 'f3.run_context'")
        if self.updated_at < self.created_at:
            raise ValueError("RunContext updated_at must be >= created_at")

        for field_name in ("run_id", "correlation_id", "request_id"):
            meta_val = getattr(self.metadata, field_name)
            own_val = getattr(self, field_name)
            if meta_val is not None and own_val is not None and meta_val != own_val:
                raise ValueError(
                    f"RunContext metadata.{field_name} must match {field_name} when both are set"
                )

        seen_artifacts: dict[str, ArtifactReference] = {}
        for ref in self.artifact_references:
            existing = seen_artifacts.get(ref.artifact_id)
            if existing is not None and existing != ref:
                raise ValueError(
                    f"Conflicting duplicate artifact_id '{ref.artifact_id}' in RunContext"
                )
            seen_artifacts[ref.artifact_id] = ref

        return self


class RunContextSnapshot(BaseModel):
    """Immutable point-in-time snapshot of a RunContext coordinated by A1 (F3.2)."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="f3.run_context_snapshot")
    )
    snapshot_id: SnapshotId
    sequence_number: int = Field(ge=0)
    parent_snapshot_id: SnapshotId | None = None
    context: RunContext
    recorded_at: UtcDatetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _validate_snapshot_invariants(self) -> RunContextSnapshot:
        if self.metadata.schema_name != "f3.run_context_snapshot":
            raise ValueError(
                "RunContextSnapshot metadata.schema_name must be 'f3.run_context_snapshot'"
            )
        if self.sequence_number == 0 and self.parent_snapshot_id is not None:
            raise ValueError("Initial snapshot (sequence_number=0) must have no parent_snapshot_id")
        if self.sequence_number > 0 and self.parent_snapshot_id is None:
            raise ValueError("Derived snapshot (sequence_number>0) must set parent_snapshot_id")
        if self.parent_snapshot_id is not None and self.parent_snapshot_id == self.snapshot_id:
            raise ValueError("Snapshot cannot reference itself as parent_snapshot_id")

        for field_name in ("run_id", "correlation_id", "request_id"):
            meta_val = getattr(self.metadata, field_name)
            ctx_val = getattr(self.context, field_name)
            if meta_val is not None and ctx_val is not None and meta_val != ctx_val:
                raise ValueError(
                    f"RunContextSnapshot metadata.{field_name} must match context.{field_name}"
                )
        return self


class ContextUpdateProposal(BaseModel):
    """Typed proposed context updates returned by domain tasks for A1 evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    source_snapshot_id: SnapshotId
    producer: str = Field(min_length=1, max_length=128)
    task_id: TaskId | None = None
    objective_reference: str | None = Field(default=None, min_length=1, max_length=512)
    task_type: str | None = Field(default=None, min_length=1, max_length=64)
    dataset_reference: DatasetReference | None = None
    config_reference: ConfigReference | None = None
    random_seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    budget_reference: BudgetReference | None = None
    privacy_decision: PrivacyDecisionReference | None = None
    active_plan_id: PlanId | None = None
    active_candidate_id: CandidateId | None = None
    active_experiment_id: ExperimentId | None = None
    add_artifact_references: tuple[ArtifactReference, ...] = ()
    workflow_stage: str | None = Field(default=None, min_length=1, max_length=64)
    execution_summary_updates: SafeMetadataMap = Field(default_factory=empty_safe_mapping)

    @field_validator("producer")
    @classmethod
    def _validate_producer(cls, value: str) -> str:
        validated = validate_producer_name(value)
        if validated is None:
            raise ValueError("ContextUpdateProposal.producer is required")
        return validated

    @field_validator("objective_reference")
    @classmethod
    def _validate_objective_reference(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_safe_reference_text(value, field_name="objective_reference")


def _merge_artifact_references(
    existing: tuple[ArtifactReference, ...],
    additions: Sequence[ArtifactReference],
) -> tuple[ArtifactReference, ...]:
    merged: dict[str, ArtifactReference] = {ref.artifact_id: ref for ref in existing}
    for ref in additions:
        prior = merged.get(ref.artifact_id)
        if prior is not None and prior != ref:
            raise ContractValidationError(
                "Conflicting ArtifactReference for existing artifact_id",
                issues=(f"artifact_id={ref.artifact_id}",),
            )
        merged[ref.artifact_id] = ref
    return tuple(merged.values())


def derive_next_snapshot(
    current: RunContextSnapshot,
    *,
    next_snapshot_id: SnapshotId,
    proposal: ContextUpdateProposal | None = None,
    updates: Mapping[str, Any] | None = None,
    producer: str = "A1",
    recorded_at: datetime | None = None,
) -> RunContextSnapshot:
    """Derive the next immutable RunContextSnapshot without mutating prior snapshots.

    Intended for A1 workflow coordination: preserves stable logical run/correlation IDs,
    merges accepted proposal fields and explicit updates into a new RunContext, and records
    lineage to ``current.snapshot_id``.
    """
    if next_snapshot_id == current.snapshot_id:
        raise ContractValidationError(
            "Next snapshot_id must differ from current snapshot_id",
            issues=(f"snapshot_id={next_snapshot_id}",),
        )

    if proposal is not None and proposal.source_snapshot_id != current.snapshot_id:
        raise ContractValidationError(
            "ContextUpdateProposal source_snapshot_id does not match current snapshot",
            issues=(
                f"expected '{current.snapshot_id}', got '{proposal.source_snapshot_id}'",
            ),
        )

    explicit_updates = dict(updates or {})
    attempted_immutable = sorted(
        key for key in explicit_updates if key in _IMMUTABLE_IDENTITY_FIELDS
    )
    if attempted_immutable:
        raise ContractValidationError(
            "Immutable run identity fields cannot be modified across snapshots",
            issues=tuple(f"immutable field '{k}'" for k in attempted_immutable),
        )

    effective_recorded_at = (
        ensure_utc_datetime(recorded_at) if recorded_at is not None else utc_now()
    )

    next_payload: dict[str, Any] = {
        field_name: getattr(current.context, field_name)
        for field_name in RunContext.model_fields
    }
    summary_merged = dict(current.context.execution_summary)
    artifacts_merged = current.context.artifact_references

    if proposal is not None:
        proposal_fields = (
            "task_id",
            "objective_reference",
            "task_type",
            "dataset_reference",
            "config_reference",
            "random_seed",
            "budget_reference",
            "privacy_decision",
            "active_plan_id",
            "active_candidate_id",
            "active_experiment_id",
            "workflow_stage",
        )
        for field_name in proposal_fields:
            val = getattr(proposal, field_name)
            if val is not None:
                next_payload[field_name] = val
        if proposal.add_artifact_references:
            artifacts_merged = _merge_artifact_references(
                artifacts_merged,
                proposal.add_artifact_references,
            )
        if proposal.execution_summary_updates:
            summary_merged.update(proposal.execution_summary_updates)

    if "artifact_references" in explicit_updates:
        raw_refs = explicit_updates.pop("artifact_references")
        next_payload["artifact_references"] = tuple(raw_refs)
    else:
        next_payload["artifact_references"] = artifacts_merged

    if "execution_summary" in explicit_updates:
        raw_summary = explicit_updates.pop("execution_summary")
        if not isinstance(raw_summary, Mapping):
            raise ContractValidationError("execution_summary update must be a mapping")
        summary_merged.update(raw_summary)
    next_payload["execution_summary"] = summary_merged

    if "updated_at" in explicit_updates:
        explicit_updated_at = ensure_utc_datetime(explicit_updates.pop("updated_at"))
        if explicit_updated_at < current.context.updated_at:
            raise ContractValidationError(
                "Updated context timestamp cannot move earlier than previous snapshot",
                issues=("updated_at < current.context.updated_at",),
            )
        next_payload["updated_at"] = explicit_updated_at
    else:
        next_payload["updated_at"] = (
            effective_recorded_at
            if effective_recorded_at >= current.context.updated_at
            else current.context.updated_at
        )

    next_payload.update(explicit_updates)
    next_payload["metadata"] = ContractMetadata(
        schema_name="f3.run_context",
        schema_version=current.context.metadata.schema_version,
        created_at=effective_recorded_at,
        producer=producer,
        run_id=current.context.run_id,
        correlation_id=current.context.correlation_id,
        request_id=current.context.request_id,
    )

    try:
        next_context = RunContext.model_validate(next_payload)
        return RunContextSnapshot(
            metadata=ContractMetadata(
                schema_name="f3.run_context_snapshot",
                schema_version=current.metadata.schema_version,
                created_at=effective_recorded_at,
                producer=producer,
                run_id=next_context.run_id,
                correlation_id=next_context.correlation_id,
                request_id=next_context.request_id,
            ),
            snapshot_id=next_snapshot_id,
            sequence_number=current.sequence_number + 1,
            parent_snapshot_id=current.snapshot_id,
            context=next_context,
            recorded_at=effective_recorded_at,
        )
    except ValidationError as exc:
        raise ContractValidationError(
            "Failed to derive next RunContextSnapshot",
            issues=tuple(err.get("msg", "validation failed") for err in exc.errors()),
        ) from exc


def verify_snapshot_lineage(snapshots: Sequence[RunContextSnapshot]) -> None:
    """Verify monotonic sequence, unique snapshot IDs, parent links, and stable run identity."""
    if not snapshots:
        raise ContractValidationError("Snapshot lineage must contain at least one snapshot")

    first = snapshots[0]
    if first.sequence_number != 0 or first.parent_snapshot_id is not None:
        raise ContractValidationError(
            "Initial snapshot in lineage must have sequence_number=0 and parent_snapshot_id=None"
        )

    seen_ids: set[str] = {first.snapshot_id}
    base_run_id = first.context.run_id
    base_corr_id = first.context.correlation_id
    base_req_id = first.context.request_id

    for idx in range(1, len(snapshots)):
        prev = snapshots[idx - 1]
        curr = snapshots[idx]
        if curr.snapshot_id in seen_ids:
            raise ContractValidationError(
                "Duplicate snapshot_id in lineage",
                issues=(f"snapshot_id={curr.snapshot_id}",),
            )
        seen_ids.add(curr.snapshot_id)

        if curr.sequence_number != prev.sequence_number + 1:
            raise ContractValidationError(
                "Non-contiguous snapshot sequence_number",
                issues=(
                    f"expected {prev.sequence_number + 1}, got {curr.sequence_number}",
                ),
            )
        if curr.parent_snapshot_id != prev.snapshot_id:
            raise ContractValidationError(
                "Broken snapshot parent_snapshot_id link",
                issues=(
                    f"expected '{prev.snapshot_id}', got '{curr.parent_snapshot_id}'",
                ),
            )
        if (
            curr.context.run_id != base_run_id
            or curr.context.correlation_id != base_corr_id
            or curr.context.request_id != base_req_id
        ):
            raise ContractValidationError(
                "Run/correlation/request identity drifted across snapshot lineage"
            )
