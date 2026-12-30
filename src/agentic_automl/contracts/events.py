"""Common RunEvent envelope for direct in-process workflow reporting (F3.3)."""

from __future__ import annotations

import re
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agentic_automl.contracts.errors import ErrorInfo
from agentic_automl.contracts.identifiers import (
    ArtifactId,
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
    ContractMetadata,
    SafeMetadataMap,
    UtcDatetime,
    empty_safe_mapping,
    utc_now,
    validate_producer_name,
)

_EVENT_TYPE_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_.-]{2,127}$")


class EventCategory(StrEnum):
    """High-level categories for structured workflow events."""

    WORKFLOW = "workflow"
    TASK = "task"
    VALIDATION = "validation"
    EXPERIMENT = "experiment"
    ARTIFACT = "artifact"
    PRIVACY = "privacy"
    ERROR = "error"


class RunEvent(BaseModel):
    """Common structured lifecycle event envelope passed directly in-process (F3.3).

    A1 owns workflow transitions and dispatch; F3 defines only the shared envelope without an
    event bus or broker.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="f3.run_event")
    )
    event_type: str = Field(min_length=3, max_length=128)
    category: EventCategory = EventCategory.WORKFLOW
    occurred_at: UtcDatetime = Field(default_factory=utc_now)
    producer: str = Field(min_length=1, max_length=128)
    run_id: RunId
    correlation_id: CorrelationId
    request_id: RequestId | None = None
    task_id: TaskId | None = None
    snapshot_id: SnapshotId | None = None
    plan_id: PlanId | None = None
    candidate_id: CandidateId | None = None
    experiment_id: ExperimentId | None = None
    artifact_id: ArtifactId | None = None
    payload: SafeMetadataMap = Field(default_factory=empty_safe_mapping)
    error: ErrorInfo | None = None

    @field_validator("event_type")
    @classmethod
    def _validate_event_type(cls, value: str) -> str:
        if not _EVENT_TYPE_RE.fullmatch(value):
            raise ValueError(
                "event_type must start with a letter and contain only [A-Za-z0-9_.-] (len 3..128)"
            )
        return value

    @field_validator("producer")
    @classmethod
    def _validate_producer(cls, value: str) -> str:
        validated = validate_producer_name(value)
        if validated is None:
            raise ValueError("RunEvent.producer is required")
        return validated

    @model_validator(mode="after")
    def _validate_alignment(self) -> RunEvent:
        if self.metadata.schema_name != "f3.run_event":
            raise ValueError("RunEvent metadata.schema_name must be 'f3.run_event'")

        for field_name in ("run_id", "correlation_id", "request_id"):
            meta_val = getattr(self.metadata, field_name)
            own_val = getattr(self, field_name)
            if meta_val is not None and own_val is not None and meta_val != own_val:
                raise ValueError(
                    f"RunEvent metadata.{field_name} must match {field_name} when both are set"
                )

        if self.error is not None:
            if self.error.run_id is not None and self.error.run_id != self.run_id:
                raise ValueError("Attached ErrorInfo.run_id must match RunEvent.run_id")
            if (
                self.error.correlation_id is not None
                and self.error.correlation_id != self.correlation_id
            ):
                raise ValueError(
                    "Attached ErrorInfo.correlation_id must match RunEvent.correlation_id"
                )

        return self
