"""A1.2 — Authoritative workflow & candidate state machines with F3 RunContext snapshots."""

from __future__ import annotations

import json
import os
import threading
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from agentic_automl.agents.errors import AgentError, AgentErrorCode, make_agent_error
from agentic_automl.agents.orchestration_schemas import (
    TERMINAL_CANDIDATE_STATES,
    TERMINAL_RUN_STATES,
    CandidateRecord,
    CandidateState,
    RunState,
    StateTransitionRecord,
)
from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import (
    CandidateId,
    ContextUpdateProposal,
    ContractMetadata,
    CorrelationId,
    ErrorCategory,
    ErrorInfo,
    EventCategory,
    ExperimentId,
    PlanId,
    RequestId,
    RunContext,
    RunContextSnapshot,
    RunEvent,
    RunId,
    derive_next_snapshot,
)
from agentic_automl.data import RunLivenessState
from agentic_automl.storage import atomic_write_text, check_process_alive, load_json_state

RUN_TRANSITIONS: dict[RunState, frozenset[RunState]] = {
    RunState.INITIALIZED: frozenset(
        {
            RunState.VALIDATING_INPUT,
            RunState.PROFILING,
            RunState.PLANNING,
            RunState.CANCELLING,
            RunState.FAILED,
            RunState.CANCELLED,
            RunState.TIMED_OUT,
        }
    ),
    RunState.VALIDATING_INPUT: frozenset(
        {
            RunState.PROFILING,
            RunState.ANALYZING_TASK,
            RunState.PRIVACY_ASSESSMENT,
            RunState.PLANNING,
            RunState.CANCELLING,
            RunState.FAILED,
            RunState.CANCELLED,
            RunState.TIMED_OUT,
        }
    ),
    RunState.PROFILING: frozenset(
        {
            RunState.ANALYZING_TASK,
            RunState.PRIVACY_ASSESSMENT,
            RunState.CANCELLING,
            RunState.FAILED,
            RunState.CANCELLED,
            RunState.TIMED_OUT,
        }
    ),
    RunState.ANALYZING_TASK: frozenset(
        {
            RunState.PRIVACY_ASSESSMENT,
            RunState.PLANNING,
            RunState.CANCELLING,
            RunState.FAILED,
            RunState.CANCELLED,
            RunState.TIMED_OUT,
        }
    ),
    RunState.PRIVACY_ASSESSMENT: frozenset(
        {
            RunState.PLANNING,
            RunState.SELECTING_CANDIDATES,
            RunState.CANCELLING,
            RunState.FAILED,
            RunState.CANCELLED,
            RunState.TIMED_OUT,
        }
    ),
    RunState.PLANNING: frozenset(
        {
            RunState.SELECTING_CANDIDATES,
            RunState.EXECUTING_CANDIDATES,
            RunState.CANCELLING,
            RunState.FAILED,
            RunState.CANCELLED,
            RunState.TIMED_OUT,
        }
    ),
    RunState.SELECTING_CANDIDATES: frozenset(
        {
            RunState.PLANNING,  # Option A single bounded top-up
            RunState.EXECUTING_CANDIDATES,
            RunState.CANCELLING,
            RunState.FAILED,
            RunState.CANCELLED,
            RunState.TIMED_OUT,
        }
    ),
    RunState.EXECUTING_CANDIDATES: frozenset(
        {
            RunState.EVALUATING,
            RunState.REPLANNING,
            RunState.REPORTING,
            RunState.CANCELLING,
            RunState.COMPLETED,
            RunState.COMPLETED_WITH_WARNINGS,
            RunState.FAILED,
            RunState.CANCELLED,
            RunState.TIMED_OUT,
        }
    ),
    RunState.EVALUATING: frozenset(
        {
            RunState.REPLANNING,
            RunState.REPORTING,
            RunState.CANCELLING,
            RunState.COMPLETED,
            RunState.COMPLETED_WITH_WARNINGS,
            RunState.FAILED,
            RunState.CANCELLED,
            RunState.TIMED_OUT,
        }
    ),
    RunState.REPLANNING: frozenset(
        {
            RunState.PLANNING,
            RunState.SELECTING_CANDIDATES,
            RunState.EXECUTING_CANDIDATES,
            RunState.EVALUATING,
            RunState.REPORTING,
            RunState.CANCELLING,
            RunState.COMPLETED,
            RunState.COMPLETED_WITH_WARNINGS,
            RunState.FAILED,
            RunState.CANCELLED,
            RunState.TIMED_OUT,
        }
    ),
    RunState.REPORTING: frozenset(
        {
            RunState.CANCELLING,
            RunState.COMPLETED,
            RunState.COMPLETED_WITH_WARNINGS,
            RunState.FAILED,
            RunState.CANCELLED,
            RunState.TIMED_OUT,
        }
    ),
    RunState.CANCELLING: frozenset(
        {
            RunState.CANCELLED,
            RunState.COMPLETED_WITH_WARNINGS,
            RunState.FAILED,
            RunState.TIMED_OUT,
        }
    ),
    RunState.COMPLETED: frozenset(),
    RunState.COMPLETED_WITH_WARNINGS: frozenset(),
    RunState.FAILED: frozenset(),
    RunState.CANCELLED: frozenset(),
    RunState.TIMED_OUT: frozenset(),
}

CANDIDATE_TRANSITIONS: dict[CandidateState, frozenset[CandidateState]] = {
    CandidateState.PENDING: frozenset(
        {
            CandidateState.QUEUED,
            CandidateState.RUNNING,
            CandidateState.VALIDATION_FAILED,
            CandidateState.CANCELLED,
            CandidateState.TIMED_OUT,
        }
    ),
    CandidateState.QUEUED: frozenset(
        {
            CandidateState.RUNNING,
            CandidateState.VALIDATION_FAILED,
            CandidateState.CANCELLED,
            CandidateState.TIMED_OUT,
        }
    ),
    CandidateState.RUNNING: frozenset(
        {
            CandidateState.SUCCEEDED,
            CandidateState.VALIDATION_FAILED,
            CandidateState.RUNTIME_FAILED,
            CandidateState.RESOURCE_EXHAUSTED,
            CandidateState.CANCELLED,
            CandidateState.TIMED_OUT,
        }
    ),
    CandidateState.SUCCEEDED: frozenset(),
    CandidateState.VALIDATION_FAILED: frozenset(),
    CandidateState.RUNTIME_FAILED: frozenset(),
    CandidateState.RESOURCE_EXHAUSTED: frozenset(),
    CandidateState.CANCELLED: frozenset(),
    CandidateState.TIMED_OUT: frozenset(),
}


@dataclass
class _RunMutableRecord:
    run_id: RunId
    correlation_id: CorrelationId
    request_id: RequestId
    state: RunState = RunState.INITIALIZED
    version: int = 0
    snapshots: list[RunContextSnapshot] = field(default_factory=list)
    candidates: dict[CandidateId, CandidateRecord] = field(default_factory=dict)
    transitions: list[StateTransitionRecord] = field(default_factory=list)
    events: list[RunEvent] = field(default_factory=list)
    applied_idempotency_keys: set[str] = field(default_factory=set)
    error: ErrorInfo | None = None


class WorkflowStateService:
    """Deterministic A1-authorized state service with atomic version checks & F3 snapshots."""

    def __init__(
        self,
        workspace: ManagedWorkspace | None = None,
        *,
        process_liveness_probe: Callable[[int], bool | None] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._workspace = workspace
        self._process_liveness_probe = (
            process_liveness_probe if process_liveness_probe is not None else check_process_alive
        )
        self._runs: dict[str, _RunMutableRecord] = {}

    def _persist(self, rec: _RunMutableRecord) -> None:
        if self._workspace is None:
            return
        payload = {
            "run_id": rec.run_id,
            "correlation_id": rec.correlation_id,
            "request_id": rec.request_id,
            "state": rec.state.value,
            "version": rec.version,
            "owner_pid": os.getpid(),
            "snapshot_id": rec.snapshots[-1].snapshot_id,
            "candidates": {
                cid: c.model_dump(mode="json") for cid, c in rec.candidates.items()
            },
            "transitions": [t.model_dump(mode="json") for t in rec.transitions],
        }
        atomic_write_text(
            self._workspace,
            f"runs/{rec.run_id}/state.json",
            json.dumps(payload, indent=2),
        )

    def create_run(
        self,
        *,
        run_id: RunId,
        correlation_id: CorrelationId,
        request_id: RequestId,
        initial_context: RunContext | None = None,
    ) -> RunContextSnapshot:
        """Create a new workflow run and initial RunContextSnapshot (sequence=0)."""
        with self._lock:
            if run_id in self._runs:
                raise AgentError(
                    make_agent_error(
                        AgentErrorCode.INVALID_STATE_TRANSITION,
                        f"Run '{run_id}' already exists",
                        category=ErrorCategory.VALIDATION,
                        run_id=run_id,
                        correlation_id=correlation_id,
                    )
                )
            ctx = (
                initial_context
                if initial_context is not None
                else RunContext(
                    run_id=run_id,
                    correlation_id=correlation_id,
                    request_id=request_id,
                    workflow_stage=RunState.INITIALIZED.value,
                )
            )
            snap = RunContextSnapshot(
                snapshot_id=f"snap_{uuid.uuid4().hex[:8]}_000",
                sequence_number=0,
                parent_snapshot_id=None,
                context=ctx,
            )
            rec = _RunMutableRecord(
                run_id=run_id,
                correlation_id=correlation_id,
                request_id=request_id,
                snapshots=[snap],
            )
            self._runs[run_id] = rec
            self._persist(rec)
            return snap

    def _get_run(self, run_id: RunId) -> _RunMutableRecord:
        rec = self._runs.get(run_id)
        if rec is None:
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.INVALID_STATE_TRANSITION,
                    f"Unknown run '{run_id}'",
                    category=ErrorCategory.VALIDATION,
                    run_id=run_id,
                )
            )
        return rec

    def get_run_state(self, run_id: RunId) -> tuple[RunState, int]:
        with self._lock:
            rec = self._get_run(run_id)
            return rec.state, rec.version

    def get_latest_snapshot(self, run_id: RunId) -> RunContextSnapshot:
        with self._lock:
            rec = self._get_run(run_id)
            return rec.snapshots[-1]

    def get_snapshot_lineage(self, run_id: RunId) -> tuple[RunContextSnapshot, ...]:
        with self._lock:
            return tuple(self._get_run(run_id).snapshots)

    def get_run_liveness(self, run_id: str) -> RunLivenessState:
        """Implement D1 RunLifecycleProvider protocol from authoritative A1 state."""
        with self._lock:
            rec = self._runs.get(run_id)
            if rec is not None:
                if rec.state in {RunState.COMPLETED, RunState.COMPLETED_WITH_WARNINGS}:
                    return RunLivenessState.COMPLETED
                if rec.state in {RunState.FAILED, RunState.CANCELLED, RunState.TIMED_OUT}:
                    return RunLivenessState.TERMINATED
                return RunLivenessState.ACTIVE

            if self._workspace is None:
                return RunLivenessState.MISSING

            try:
                res = load_json_state(self._workspace, f"runs/{run_id}/state.json")
            except Exception:  # noqa: BLE001
                return RunLivenessState.AMBIGUOUS

            if not res.ok:
                return RunLivenessState.AMBIGUOUS
            if not res.exists or res.data is None:
                return RunLivenessState.MISSING
            if not isinstance(res.data, dict):
                return RunLivenessState.AMBIGUOUS

            raw_state = res.data.get("state")
            try:
                persisted_state = RunState(str(raw_state))
            except ValueError:
                return RunLivenessState.AMBIGUOUS

            if persisted_state in {RunState.COMPLETED, RunState.COMPLETED_WITH_WARNINGS}:
                return RunLivenessState.COMPLETED
            if persisted_state in {RunState.FAILED, RunState.CANCELLED, RunState.TIMED_OUT}:
                return RunLivenessState.TERMINATED

            owner_pid = res.data.get("owner_pid")
            if isinstance(owner_pid, bool) or not isinstance(owner_pid, int) or owner_pid <= 0:
                return RunLivenessState.AMBIGUOUS
            alive = self._process_liveness_probe(owner_pid)
            if alive is True:
                return RunLivenessState.ACTIVE
            if alive is False:
                return RunLivenessState.TERMINATED
            return RunLivenessState.AMBIGUOUS

    def transition_run(
        self,
        run_id: RunId,
        *,
        to_state: RunState,
        expected_version: int,
        idempotency_key: str,
        reason: str,
        authorized_by: str = "A1",
        proposal: ContextUpdateProposal | None = None,
        context_updates: Mapping[str, Any] | None = None,
        error: ErrorInfo | None = None,
    ) -> tuple[RunState, int, RunContextSnapshot]:
        """Authorize and atomically persist a legal run-level state transition."""
        if authorized_by != "A1":
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.UNAUTHORIZED_MUTATION,
                    f"Non-A1 actor '{authorized_by}' cannot mutate workflow run state",
                    category=ErrorCategory.VALIDATION,
                    run_id=run_id,
                )
            )
        with self._lock:
            rec = self._get_run(run_id)
            if idempotency_key in rec.applied_idempotency_keys:
                return rec.state, rec.version, rec.snapshots[-1]

            if expected_version != rec.version:
                raise AgentError(
                    make_agent_error(
                        AgentErrorCode.STALE_STATE_VERSION,
                        f"Stale state version for '{run_id}': expected={expected_version}, "
                        f"actual={rec.version}",
                        category=ErrorCategory.VALIDATION,
                        run_id=run_id,
                        correlation_id=rec.correlation_id,
                    )
                )

            allowed = RUN_TRANSITIONS.get(rec.state, frozenset())
            if to_state not in allowed:
                raise AgentError(
                    make_agent_error(
                        AgentErrorCode.INVALID_STATE_TRANSITION,
                        f"Illegal run transition {rec.state.value} -> {to_state.value}",
                        category=ErrorCategory.VALIDATION,
                        run_id=run_id,
                        correlation_id=rec.correlation_id,
                    )
                )

            prev_state = rec.state
            next_version = rec.version + 1
            merged_updates = dict(context_updates or {})
            merged_updates["workflow_stage"] = to_state.value

            next_snap = derive_next_snapshot(
                rec.snapshots[-1],
                next_snapshot_id=f"snap_{uuid.uuid4().hex[:8]}_{next_version:03d}",
                proposal=proposal,
                updates=merged_updates,
                producer="A1",
            )
            rec.snapshots.append(next_snap)
            rec.state = to_state
            rec.version = next_version
            if error is not None:
                rec.error = error
            rec.applied_idempotency_keys.add(idempotency_key)
            rec.transitions.append(
                StateTransitionRecord(
                    target_kind="run",
                    target_id=run_id,
                    from_state=prev_state.value,
                    to_state=to_state.value,
                    version=next_version,
                    idempotency_key=idempotency_key,
                    reason=reason,
                )
            )
            rec.events.append(
                RunEvent(
                    metadata=ContractMetadata(schema_name="f3.run_event", producer="A1"),
                    event_type=f"a1.run.{to_state.value.lower()}",
                    category=EventCategory.WORKFLOW,
                    producer="A1",
                    run_id=run_id,
                    correlation_id=rec.correlation_id,
                    request_id=rec.request_id,
                    snapshot_id=next_snap.snapshot_id,
                    payload={
                        "from_state": prev_state.value,
                        "to_state": to_state.value,
                        "state_version": next_version,
                    },
                    error=error,
                )
            )
            self._persist(rec)
            return rec.state, rec.version, next_snap

    def register_candidate(
        self,
        run_id: RunId,
        *,
        candidate_id: CandidateId,
        plan_id: PlanId,
        estimator_id: str | None = None,
        authorized_by: str = "A1",
    ) -> CandidateRecord:
        if authorized_by != "A1":
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.UNAUTHORIZED_MUTATION,
                    f"Non-A1 actor '{authorized_by}' cannot register candidates",
                    category=ErrorCategory.VALIDATION,
                    run_id=run_id,
                )
            )
        with self._lock:
            rec = self._get_run(run_id)
            if candidate_id in rec.candidates:
                return rec.candidates[candidate_id]
            cand = CandidateRecord(
                candidate_id=candidate_id,
                plan_id=plan_id,
                estimator_id=estimator_id,
            )
            rec.candidates[candidate_id] = cand
            self._persist(rec)
            return cand

    def transition_candidate(
        self,
        run_id: RunId,
        *,
        candidate_id: CandidateId,
        to_state: CandidateState,
        expected_version: int,
        idempotency_key: str,
        reason: str,
        authorized_by: str = "A1",
        experiment_id: ExperimentId | None = None,
        primary_score: float | None = None,
        error: ErrorInfo | None = None,
    ) -> CandidateRecord:
        """Authorize and atomically persist a legal candidate-level transition."""
        if authorized_by != "A1":
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.UNAUTHORIZED_MUTATION,
                    f"Non-A1 actor '{authorized_by}' cannot mutate candidate state",
                    category=ErrorCategory.VALIDATION,
                    run_id=run_id,
                )
            )
        with self._lock:
            rec = self._get_run(run_id)
            cand = rec.candidates.get(candidate_id)
            if cand is None:
                raise AgentError(
                    make_agent_error(
                        AgentErrorCode.INVALID_STATE_TRANSITION,
                        f"Unknown candidate '{candidate_id}' in run '{run_id}'",
                        category=ErrorCategory.VALIDATION,
                        run_id=run_id,
                    )
                )
            if idempotency_key in rec.applied_idempotency_keys:
                return cand
            if expected_version != cand.version:
                raise AgentError(
                    make_agent_error(
                        AgentErrorCode.STALE_STATE_VERSION,
                        f"Stale candidate version for '{candidate_id}': "
                        f"expected={expected_version}, actual={cand.version}",
                        category=ErrorCategory.VALIDATION,
                        run_id=run_id,
                    )
                )
            allowed = CANDIDATE_TRANSITIONS.get(cand.state, frozenset())
            if to_state not in allowed:
                raise AgentError(
                    make_agent_error(
                        AgentErrorCode.INVALID_STATE_TRANSITION,
                        f"Illegal candidate transition {cand.state.value} -> {to_state.value}",
                        category=ErrorCategory.VALIDATION,
                        run_id=run_id,
                    )
                )

            prev_state = cand.state
            next_cand = cand.model_copy(
                update={
                    "state": to_state,
                    "version": cand.version + 1,
                    "experiment_id": (
                        experiment_id if experiment_id is not None else cand.experiment_id
                    ),
                    "primary_score": (
                        primary_score if primary_score is not None else cand.primary_score
                    ),
                    "error": error if error is not None else cand.error,
                }
            )
            rec.candidates[candidate_id] = next_cand
            rec.applied_idempotency_keys.add(idempotency_key)
            rec.transitions.append(
                StateTransitionRecord(
                    target_kind="candidate",
                    target_id=candidate_id,
                    from_state=prev_state.value,
                    to_state=to_state.value,
                    version=next_cand.version,
                    idempotency_key=idempotency_key,
                    reason=reason,
                )
            )
            rec.events.append(
                RunEvent(
                    metadata=ContractMetadata(schema_name="f3.run_event", producer="A1"),
                    event_type=f"a1.candidate.{to_state.value.lower()}",
                    category=EventCategory.TASK,
                    producer="A1",
                    run_id=run_id,
                    correlation_id=rec.correlation_id,
                    request_id=rec.request_id,
                    candidate_id=candidate_id,
                    plan_id=cand.plan_id,
                    experiment_id=next_cand.experiment_id,
                    payload={
                        "from_state": prev_state.value,
                        "to_state": to_state.value,
                        "candidate_version": next_cand.version,
                    },
                    error=error,
                )
            )
            self._persist(rec)
            return next_cand

    def get_candidates(self, run_id: RunId) -> tuple[CandidateRecord, ...]:
        with self._lock:
            return tuple(self._get_run(run_id).candidates.values())

    def get_succeeded_candidates(self, run_id: RunId) -> tuple[CandidateRecord, ...]:
        """Return valid completed candidate results preserved across partial failures."""
        with self._lock:
            return tuple(
                c
                for c in self._get_run(run_id).candidates.values()
                if c.state == CandidateState.SUCCEEDED
            )

    def get_events(self, run_id: RunId) -> tuple[RunEvent, ...]:
        with self._lock:
            return tuple(self._get_run(run_id).events)

    def get_transitions(self, run_id: RunId) -> tuple[StateTransitionRecord, ...]:
        with self._lock:
            return tuple(self._get_run(run_id).transitions)

    def is_terminal(self, run_id: RunId) -> bool:
        with self._lock:
            return self._get_run(run_id).state in TERMINAL_RUN_STATES

    def get_non_terminal_candidates(self, run_id: RunId) -> tuple[CandidateRecord, ...]:
        with self._lock:
            return tuple(
                c
                for c in self._get_run(run_id).candidates.values()
                if c.state not in TERMINAL_CANDIDATE_STATES
            )
