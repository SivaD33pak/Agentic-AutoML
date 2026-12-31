"""A1 — Typed orchestration schemas for registry, state machines, budgets & cancellation."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agentic_automl.contracts import (
    CandidateId,
    ContractMetadata,
    CorrelationId,
    ErrorInfo,
    ExperimentId,
    PlanId,
    RequestId,
    RunContextSnapshot,
    RunEvent,
    RunId,
    TaskId,
    UtcDatetime,
    utc_now,
)
from agentic_automl.evaluation import SelectionRecord
from agentic_automl.reporting import RenderedReportOutput


class TrustClass(StrEnum):
    """Execution trust classification for A1.1 hybrid registry entries."""

    DETERMINISTIC_CORE = "deterministic_core"
    SANDBOXED_EXECUTION = "sandboxed_execution"
    LLM_REASONING = "llm_reasoning"


class CapabilityKind(StrEnum):
    """Distinguishes LLM reasoning agents from deterministic Python services."""

    LLM_AGENT = "llm_agent"
    DETERMINISTIC_SERVICE = "deterministic_service"


class ServiceCapabilityEntry(BaseModel):
    """A1.1 registered capability metadata for an agent or deterministic service."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    service_id: str = Field(min_length=2, max_length=64)
    capability: str = Field(min_length=2, max_length=64)
    kind: CapabilityKind
    contract_schema: str = Field(min_length=2, max_length=128)
    contract_version: str = Field(default="1.0", min_length=1, max_length=32)
    trust_class: TrustClass
    permissions: frozenset[str] = Field(default_factory=frozenset)
    available: bool = True
    max_concurrency: int = Field(default=1, ge=1, le=32)
    estimated_memory_mb: int = Field(default=128, ge=1, le=131_072)
    fallback_service_id: str | None = Field(default=None, max_length=64)
    description: str = Field(min_length=3, max_length=256)


class RunState(StrEnum):
    """Authoritative A1.2 workflow run states (terminal outcomes match A1 spec)."""

    INITIALIZED = "INITIALIZED"
    VALIDATING_INPUT = "VALIDATING_INPUT"
    PROFILING = "PROFILING"
    ANALYZING_TASK = "ANALYZING_TASK"
    PRIVACY_ASSESSMENT = "PRIVACY_ASSESSMENT"
    PLANNING = "PLANNING"
    SELECTING_CANDIDATES = "SELECTING_CANDIDATES"
    EXECUTING_CANDIDATES = "EXECUTING_CANDIDATES"
    EVALUATING = "EVALUATING"
    REPLANNING = "REPLANNING"
    REPORTING = "REPORTING"
    CANCELLING = "CANCELLING"
    # Terminal outcomes
    COMPLETED = "COMPLETED"
    COMPLETED_WITH_WARNINGS = "COMPLETED_WITH_WARNINGS"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMED_OUT = "TIMED_OUT"


TERMINAL_RUN_STATES: frozenset[RunState] = frozenset(
    {
        RunState.COMPLETED,
        RunState.COMPLETED_WITH_WARNINGS,
        RunState.FAILED,
        RunState.CANCELLED,
        RunState.TIMED_OUT,
    }
)


class CandidateState(StrEnum):
    """Authoritative A1.2 per-candidate states kept separate from RunState."""

    PENDING = "PENDING"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    VALIDATION_FAILED = "VALIDATION_FAILED"
    RUNTIME_FAILED = "RUNTIME_FAILED"
    RESOURCE_EXHAUSTED = "RESOURCE_EXHAUSTED"
    CANCELLED = "CANCELLED"
    TIMED_OUT = "TIMED_OUT"


TERMINAL_CANDIDATE_STATES: frozenset[CandidateState] = frozenset(
    {
        CandidateState.SUCCEEDED,
        CandidateState.VALIDATION_FAILED,
        CandidateState.RUNTIME_FAILED,
        CandidateState.RESOURCE_EXHAUSTED,
        CandidateState.CANCELLED,
        CandidateState.TIMED_OUT,
    }
)


class CancellationPhase(StrEnum):
    """Observable cooperative cancellation lifecycle stages (A1.3)."""

    NOT_REQUESTED = "not_requested"
    REQUESTED = "requested"
    ACKNOWLEDGED = "acknowledged"
    COMPLETED = "completed"
    CLEANUP_TIMED_OUT = "cleanup_timed_out"
    CLEANUP_FAILED = "cleanup_failed"


class CancellationRecord(BaseModel):
    """Observable record of cooperative cancellation & owner cleanup outcomes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    phase: CancellationPhase = CancellationPhase.NOT_REQUESTED
    reason: str | None = Field(default=None, max_length=256)
    requested_at: UtcDatetime | None = None
    acknowledged_at: UtcDatetime | None = None
    completed_at: UtcDatetime | None = None
    owners_notified: tuple[str, ...] = ()
    owners_acknowledged: tuple[str, ...] = ()
    cleanup_errors: tuple[str, ...] = ()
    preserved_candidate_ids: tuple[CandidateId, ...] = ()


class RunBudgetPolicy(BaseModel):
    """Authoritative A1 run-level resource and iteration ceilings (A1.4)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    budget_id: str = Field(min_length=3, max_length=128)
    run_timeout_seconds: float = Field(default=600.0, gt=0.0, le=86_400.0)
    task_timeout_seconds: float = Field(default=120.0, gt=0.0, le=3_600.0)
    max_candidates: int = Field(default=5, ge=1, le=25)
    max_total_experiments: int = Field(default=20, ge=1, le=200)
    max_llm_calls: int = Field(default=12, ge=1, le=100)
    max_llm_tokens: int = Field(default=65_536, ge=256, le=2_000_000)
    max_revisions: int = Field(default=3, ge=0, le=10)
    max_top_ups: int = Field(default=1, ge=0, le=1)
    max_transient_retries: int = Field(default=1, ge=0, le=5)


class BudgetConsumption(BaseModel):
    """Live tracked consumption under A1's global budget policy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidates_dispatched: int = Field(default=0, ge=0)
    experiments_executed: int = Field(default=0, ge=0)
    llm_calls_used: int = Field(default=0, ge=0)
    llm_tokens_used: int = Field(default=0, ge=0)
    revisions_used: int = Field(default=0, ge=0)
    top_ups_used: int = Field(default=0, ge=0)
    retries_used: int = Field(default=0, ge=0)


class DispatchAuthorization(BaseModel):
    """Traceable A1.1 dispatch decision with idempotency and fallback tracking."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: TaskId
    run_id: RunId
    idempotency_key: str = Field(min_length=3, max_length=128)
    requested_service_id: str = Field(min_length=2, max_length=64)
    effective_service_id: str = Field(min_length=2, max_length=64)
    used_fallback: bool = False
    fallback_reason: str | None = Field(default=None, max_length=256)
    dependencies_satisfied: tuple[TaskId, ...] = ()
    a1_approval_id: str = Field(min_length=3, max_length=128)
    dispatched_at: UtcDatetime = Field(default_factory=utc_now)


class StateTransitionRecord(BaseModel):
    """Audit record of one A1-authorized state transition."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_kind: str = Field(pattern=r"^(run|candidate)$")
    target_id: str = Field(min_length=3, max_length=128)
    from_state: str
    to_state: str
    version: int = Field(ge=0)
    idempotency_key: str = Field(min_length=3, max_length=128)
    reason: str = Field(min_length=1, max_length=512)
    occurred_at: UtcDatetime = Field(default_factory=utc_now)


class CandidateRecord(BaseModel):
    """Per-candidate authoritative lifecycle & outcome record managed by A1."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: CandidateId
    plan_id: PlanId
    experiment_id: ExperimentId | None = None
    state: CandidateState = CandidateState.PENDING
    version: int = Field(default=0, ge=0)
    revision_count: int = Field(default=0, ge=0)
    estimator_id: str | None = None
    primary_score: float | None = None
    error: ErrorInfo | None = None
    updated_at: UtcDatetime = Field(default_factory=utc_now)


class WorkflowRunRecord(BaseModel):
    """Complete authoritative A1 run record returned to callers and UI layers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="a1.workflow_run", producer="A1")
    )
    run_id: RunId
    correlation_id: CorrelationId
    request_id: RequestId
    state: RunState
    version: int = Field(ge=0)
    snapshot: RunContextSnapshot
    budget_policy: RunBudgetPolicy
    budget_consumption: BudgetConsumption
    candidates: tuple[CandidateRecord, ...] = ()
    cancellation: CancellationRecord = Field(default_factory=CancellationRecord)
    selection_record: SelectionRecord | None = None
    report: RenderedReportOutput | None = None
    warnings: tuple[str, ...] = ()
    error: ErrorInfo | None = None
    transitions: tuple[StateTransitionRecord, ...] = ()
    events: tuple[RunEvent, ...] = ()
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    started_at: UtcDatetime = Field(default_factory=utc_now)
    finished_at: UtcDatetime | None = None
