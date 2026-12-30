"""Shared identifier contracts and ownership conventions for Agentic AutoML (F3.1)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict

_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,127}$")


class IdentifierKind(StrEnum):
    """Lifecycle entity kinds for typed shared identifiers."""

    RUN = "run"
    TASK = "task"
    PLAN = "plan"
    CANDIDATE = "candidate"
    EXPERIMENT = "experiment"
    ARTIFACT = "artifact"
    REQUEST = "request"
    CORRELATION = "correlation"
    SNAPSHOT = "snapshot"


@dataclass(frozen=True)
class IdentifierOwnershipSpec:
    """Documents authoritative generation and lifecycle rules for an identifier kind."""

    kind: IdentifierKind
    owner: str
    recommended_prefix: str
    uniqueness_scope: str
    retry_invariant: bool
    lifecycle_note: str


IDENTIFIER_OWNERSHIP: Mapping[IdentifierKind, IdentifierOwnershipSpec] = MappingProxyType(
    {
        IdentifierKind.RUN: IdentifierOwnershipSpec(
            kind=IdentifierKind.RUN,
            owner="A1",
            recommended_prefix="run",
            uniqueness_scope="workspace",
            retry_invariant=True,
            lifecycle_note="Created for a new workflow run; stable across tasks and snapshots.",
        ),
        IdentifierKind.TASK: IdentifierOwnershipSpec(
            kind=IdentifierKind.TASK,
            owner="A1",
            recommended_prefix="task",
            uniqueness_scope="run",
            retry_invariant=True,
            lifecycle_note=(
                "Created for a logical workflow task; retries retain logical task identity."
            ),
        ),
        IdentifierKind.PLAN: IdentifierOwnershipSpec(
            kind=IdentifierKind.PLAN,
            owner="A2",
            recommended_prefix="plan",
            uniqueness_scope="run",
            retry_invariant=True,
            lifecycle_note=(
                "Created when a plan entity is authored; revisions preserve lineage to prior plans."
            ),
        ),
        IdentifierKind.CANDIDATE: IdentifierOwnershipSpec(
            kind=IdentifierKind.CANDIDATE,
            owner="Planning/Pipeline Workflow (A2/A3/A1)",
            recommended_prefix="cand",
            uniqueness_scope="run",
            retry_invariant=True,
            lifecycle_note="Created for a logical candidate; stable across execution and results.",
        ),
        IdentifierKind.EXPERIMENT: IdentifierOwnershipSpec(
            kind=IdentifierKind.EXPERIMENT,
            owner="E1",
            recommended_prefix="exp",
            uniqueness_scope="experiment_store",
            retry_invariant=True,
            lifecycle_note="Created and persisted by E1 for durable experiment records.",
        ),
        IdentifierKind.ARTIFACT: IdentifierOwnershipSpec(
            kind=IdentifierKind.ARTIFACT,
            owner="S3",
            recommended_prefix="art",
            uniqueness_scope="artifact_store",
            retry_invariant=True,
            lifecycle_note="Registered by S3; stable for the lifetime of the stored artifact.",
        ),
        IdentifierKind.REQUEST: IdentifierOwnershipSpec(
            kind=IdentifierKind.REQUEST,
            owner="A1 or originating request boundary",
            recommended_prefix="req",
            uniqueness_scope="request_boundary",
            retry_invariant=True,
            lifecycle_note="Assigned at the originating boundary and propagated across calls.",
        ),
        IdentifierKind.CORRELATION: IdentifierOwnershipSpec(
            kind=IdentifierKind.CORRELATION,
            owner="A1 or originating request boundary",
            recommended_prefix="corr",
            uniqueness_scope="workflow_trace",
            retry_invariant=True,
            lifecycle_note="Propagated across events, errors, logs, and domain boundaries.",
        ),
        IdentifierKind.SNAPSHOT: IdentifierOwnershipSpec(
            kind=IdentifierKind.SNAPSHOT,
            owner="A1",
            recommended_prefix="snap",
            uniqueness_scope="run",
            retry_invariant=True,
            lifecycle_note="Assigned by A1 when recording each immutable RunContextSnapshot.",
        ),
    }
)


def validate_identifier(value: str, *, kind: IdentifierKind) -> str:
    """Validate a shared identifier at contract boundaries without generating IDs."""
    if not isinstance(value, str):
        raise ValueError(f"{kind.value}_id must be a string")

    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{kind.value}_id must not be empty or whitespace")
    if "\x00" in cleaned:
        raise ValueError(f"{kind.value}_id must not contain NUL bytes")
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise ValueError(
            f"{kind.value}_id must not contain path separators or traversal segments"
        )
    if "@" in cleaned:
        raise ValueError(f"{kind.value}_id must not contain '@' or email-like PII")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError(f"{kind.value}_id must not contain control characters")
    if not _IDENTIFIER_PATTERN.fullmatch(cleaned):
        raise ValueError(
            f"{kind.value}_id must be 3-128 chars starting with [A-Za-z0-9] "
            "and containing only [A-Za-z0-9._-]"
        )
    return cleaned


def _make_validator(kind: IdentifierKind):
    def _validate(value: str) -> str:
        return validate_identifier(value, kind=kind)

    return _validate


RunId = Annotated[str, AfterValidator(_make_validator(IdentifierKind.RUN))]
TaskId = Annotated[str, AfterValidator(_make_validator(IdentifierKind.TASK))]
PlanId = Annotated[str, AfterValidator(_make_validator(IdentifierKind.PLAN))]
CandidateId = Annotated[str, AfterValidator(_make_validator(IdentifierKind.CANDIDATE))]
ExperimentId = Annotated[str, AfterValidator(_make_validator(IdentifierKind.EXPERIMENT))]
ArtifactId = Annotated[str, AfterValidator(_make_validator(IdentifierKind.ARTIFACT))]
RequestId = Annotated[str, AfterValidator(_make_validator(IdentifierKind.REQUEST))]
CorrelationId = Annotated[str, AfterValidator(_make_validator(IdentifierKind.CORRELATION))]
SnapshotId = Annotated[str, AfterValidator(_make_validator(IdentifierKind.SNAPSHOT))]


class CorrelationContext(BaseModel):
    """Immutable correlation reference bundle shared across workflow boundaries."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    run_id: RunId | None = None
    correlation_id: CorrelationId | None = None
    request_id: RequestId | None = None
    task_id: TaskId | None = None
