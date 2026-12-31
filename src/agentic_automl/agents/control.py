"""A1.3 & A1.4 — Deadlines, cooperative cancellation, retries, recovery & budget control."""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Protocol, TypeVar

from agentic_automl.agents.errors import AgentError, AgentErrorCode, make_agent_error
from agentic_automl.agents.orchestration_schemas import (
    BudgetConsumption,
    CancellationPhase,
    CancellationRecord,
    CandidateState,
    RunBudgetPolicy,
    RunState,
)
from agentic_automl.agents.plan_schemas import PlanGenerationRequest
from agentic_automl.agents.selection_schemas import (
    AllowanceProposal,
    CandidateAllocation,
    TopUpRecommendation,
)
from agentic_automl.agents.settings import AgentSettings
from agentic_automl.agents.state_service import WorkflowStateService
from agentic_automl.contracts import (
    BudgetReference,
    CorrelationId,
    ErrorCategory,
    ErrorInfo,
    RequestId,
    RunId,
    TaskId,
    utc_now,
)

T = TypeVar("T")


class CancellationOwner(Protocol):
    """Execution-owner hook invoked by A1 during cooperative cancellation."""

    owner_name: str

    def signal_cancel(self, run_id: str) -> bool: ...

    def cleanup_after_cancel(
        self, run_id: str, *, timeout_seconds: float
    ) -> tuple[bool, str | None]: ...


class DeadlineManager:
    """Enforces outermost run deadline -> bounded task deadline -> service timeout."""

    def __init__(self, *, run_timeout_seconds: float, started_at: datetime | None = None) -> None:
        self._started_at = started_at if started_at is not None else datetime.now(UTC)
        self._run_deadline = self._started_at + timedelta(seconds=run_timeout_seconds)

    @property
    def run_deadline(self) -> datetime:
        return self._run_deadline

    def remaining_run_seconds(self, now: datetime | None = None) -> float:
        cur = now if now is not None else datetime.now(UTC)
        return (self._run_deadline - cur).total_seconds()

    def is_run_expired(self, now: datetime | None = None) -> bool:
        return self.remaining_run_seconds(now) <= 0.0

    def task_deadline(self, requested_task_seconds: float, now: datetime | None = None) -> datetime:
        cur = now if now is not None else datetime.now(UTC)
        rem = self.remaining_run_seconds(cur)
        if rem <= 0.0:
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.DEADLINE_EXCEEDED,
                    "Run deadline expired before task allocation",
                    category=ErrorCategory.RESOURCE,
                )
            )
        bounded = min(requested_task_seconds, rem)
        return cur + timedelta(seconds=bounded)

    def service_timeout_seconds(
        self,
        *,
        task_deadline_at: datetime,
        requested_service_seconds: float,
        now: datetime | None = None,
    ) -> float:
        cur = now if now is not None else datetime.now(UTC)
        rem_run = self.remaining_run_seconds(cur)
        rem_task = (task_deadline_at - cur).total_seconds()
        effective = min(requested_service_seconds, rem_task, rem_run)
        if effective <= 0.0:
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.DEADLINE_EXCEEDED,
                    "Task or run deadline exhausted before service call",
                    category=ErrorCategory.RESOURCE,
                )
            )
        return effective


class CancellationCoordinator:
    """A1.3 cooperative cancellation preserving completed valid results."""

    def __init__(self, settings: AgentSettings | None = None) -> None:
        self._settings = settings if settings is not None else AgentSettings()
        self._lock = threading.RLock()
        self._cancel_events: dict[str, threading.Event] = {}
        self._records: dict[str, CancellationRecord] = {}
        self._owners: dict[str, list[CancellationOwner]] = {}

    def get_cancel_event(self, run_id: RunId) -> threading.Event:
        with self._lock:
            ev = self._cancel_events.get(run_id)
            if ev is None:
                ev = threading.Event()
                self._cancel_events[run_id] = ev
            return ev

    def register_owner(self, run_id: RunId, owner: CancellationOwner) -> None:
        with self._lock:
            self._owners.setdefault(run_id, []).append(owner)

    def is_cancelled(self, run_id: RunId) -> bool:
        return self.get_cancel_event(run_id).is_set()

    def get_record(self, run_id: RunId) -> CancellationRecord:
        with self._lock:
            return self._records.get(run_id, CancellationRecord())

    def request_and_coordinate(
        self,
        *,
        run_id: RunId,
        state_service: WorkflowStateService,
        reason: str = "User requested cancellation",
        cleanup_timeout_seconds: float | None = None,
    ) -> CancellationRecord:
        """Stop new dispatch, notify owners, await bounded cleanup & preserve SUCCEEDED results."""
        ev = self.get_cancel_event(run_id)
        ev.set()
        req_at = utc_now()
        timeout = (
            cleanup_timeout_seconds
            if cleanup_timeout_seconds is not None
            else self._settings.a1_cancellation_cleanup_timeout_seconds
        )

        # Preserve any already SUCCEEDED candidates; cancel non-terminal ones.
        succeeded_ids = tuple(
            c.candidate_id for c in state_service.get_succeeded_candidates(run_id)
        )
        for cand in state_service.get_non_terminal_candidates(run_id):
            state_service.transition_candidate(
                run_id,
                candidate_id=cand.candidate_id,
                to_state=CandidateState.CANCELLED,
                expected_version=cand.version,
                idempotency_key=f"cancel_cand:{run_id}:{cand.candidate_id}",
                reason=reason,
            )

        with self._lock:
            owners = list(self._owners.get(run_id, ()))

        notified: list[str] = []
        acknowledged: list[str] = []
        cleanup_errors: list[str] = []
        timed_out = False

        for owner in owners:
            notified.append(owner.owner_name)
            try:
                if owner.signal_cancel(run_id):
                    acknowledged.append(owner.owner_name)
            except Exception as exc:
                cleanup_errors.append(f"{owner.owner_name}:signal:{type(exc).__name__}")

        ack_at = utc_now() if acknowledged or not owners else None
        per_owner_budget = timeout / max(1, len(owners))
        for owner in owners:
            started = time.monotonic()
            try:
                ok, err_msg = owner.cleanup_after_cancel(run_id, timeout_seconds=per_owner_budget)
                if time.monotonic() - started > timeout:
                    timed_out = True
                if not ok:
                    cleanup_errors.append(
                        f"{owner.owner_name}:{err_msg or 'cleanup_failed'}"
                    )
            except Exception as exc:
                cleanup_errors.append(f"{owner.owner_name}:cleanup:{type(exc).__name__}")

        if cleanup_errors:
            phase = CancellationPhase.CLEANUP_FAILED
        elif timed_out:
            phase = CancellationPhase.CLEANUP_TIMED_OUT
        elif owners and len(acknowledged) < len(owners):
            phase = CancellationPhase.CLEANUP_TIMED_OUT
            cleanup_errors.append("One or more active owners did not acknowledge cancellation")
        else:
            phase = CancellationPhase.COMPLETED

        rec = CancellationRecord(
            phase=phase,
            reason=reason,
            requested_at=req_at,
            acknowledged_at=ack_at,
            completed_at=utc_now(),
            owners_notified=tuple(notified),
            owners_acknowledged=tuple(acknowledged),
            cleanup_errors=tuple(cleanup_errors),
            preserved_candidate_ids=succeeded_ids,
        )
        with self._lock:
            self._records[run_id] = rec
        return rec


class RetryPolicyCoordinator:
    """A1.3 explicit retry/idempotency matrix and interrupted-run recovery."""

    def __init__(self, settings: AgentSettings | None = None) -> None:
        self._settings = settings if settings is not None else AgentSettings()

    @staticmethod
    def is_transient_retryable(error: ErrorInfo | None) -> bool:
        """Retry transport/provider/infra errors only; never retry validation or unsafe errors."""
        if error is None or error.retryable is not True:
            return False
        if error.category in {
            ErrorCategory.VALIDATION,
            ErrorCategory.PRIVACY,
            ErrorCategory.CONTRACT,
        }:
            return False
        return error.category in {ErrorCategory.PROVIDER, ErrorCategory.PERSISTENCE}

    def execute_with_transient_retry(
        self,
        *,
        task_id: TaskId,
        fn: Callable[[TaskId, int], tuple[T, ErrorInfo | None]],
        max_retries: int | None = None,
    ) -> tuple[T, int, ErrorInfo | None]:
        """Execute operation with bounded transient retries preserving logical task_id."""
        limit = (
            max_retries if max_retries is not None else self._settings.a1_max_transient_retries
        )
        attempt = 0
        while True:
            result, err = fn(task_id, attempt)
            if err is None:
                return result, attempt + 1, None
            if attempt >= limit or not self.is_transient_retryable(err):
                return result, attempt + 1, err
            attempt += 1

    def recover_interrupted_run(
        self,
        *,
        run_id: RunId,
        state_service: WorkflowStateService,
    ) -> tuple[RunState, tuple[str, ...]]:
        """Safely recover an interrupted run preserving SUCCEEDED work without unsafe replay."""
        succeeded = tuple(c.candidate_id for c in state_service.get_succeeded_candidates(run_id))
        for cand in state_service.get_non_terminal_candidates(run_id):
            target = (
                CandidateState.RUNTIME_FAILED
                if cand.state == CandidateState.RUNNING
                else CandidateState.CANCELLED
            )
            state_service.transition_candidate(
                run_id,
                candidate_id=cand.candidate_id,
                to_state=target,
                expected_version=cand.version,
                idempotency_key=f"recover_cand:{run_id}:{cand.candidate_id}",
                reason="Interrupted run recovery marked non-terminal candidate closed",
            )
        cur_state, ver = state_service.get_run_state(run_id)
        if cur_state not in {
            RunState.COMPLETED,
            RunState.COMPLETED_WITH_WARNINGS,
            RunState.FAILED,
            RunState.CANCELLED,
            RunState.TIMED_OUT,
        }:
            target_run_state = (
                RunState.COMPLETED_WITH_WARNINGS if succeeded else RunState.FAILED
            )
            state_service.transition_run(
                run_id,
                to_state=target_run_state,
                expected_version=ver,
                idempotency_key=f"recover_run:{run_id}:{ver}",
                reason="Interrupted run recovery finalized run preserving valid completed results",
            )
            cur_state = target_run_state
        return cur_state, succeeded


class RunBudgetManager:
    """A1.4 authoritative run budget & allowance gate (planning vs execution distinct)."""

    def __init__(self, policy: RunBudgetPolicy) -> None:
        self._policy = policy
        self._consumption = BudgetConsumption()
        self._lock = threading.RLock()

    @property
    def policy(self) -> RunBudgetPolicy:
        return self._policy

    @property
    def consumption(self) -> BudgetConsumption:
        with self._lock:
            return self._consumption

    def remaining_candidates(self) -> int:
        with self._lock:
            return max(0, self._policy.max_candidates - self._consumption.candidates_dispatched)

    def remaining_experiments(self) -> int:
        with self._lock:
            return max(
                0, self._policy.max_total_experiments - self._consumption.experiments_executed
            )

    def remaining_llm_calls(self) -> int:
        with self._lock:
            return max(0, self._policy.max_llm_calls - self._consumption.llm_calls_used)

    def remaining_revisions(self) -> int:
        with self._lock:
            return max(0, self._policy.max_revisions - self._consumption.revisions_used)

    def record_llm_usage(self, *, calls: int, tokens: int) -> None:
        with self._lock:
            next_calls = self._consumption.llm_calls_used + calls
            next_tokens = self._consumption.llm_tokens_used + tokens
            if next_calls > self._policy.max_llm_calls or next_tokens > self._policy.max_llm_tokens:
                raise AgentError(
                    make_agent_error(
                        AgentErrorCode.BUDGET_EXCEEDED,
                        "LLM call or token budget ceiling exceeded",
                        category=ErrorCategory.RESOURCE,
                    )
                )
            self._consumption = self._consumption.model_copy(
                update={"llm_calls_used": next_calls, "llm_tokens_used": next_tokens}
            )

    def record_experiment_execution(self, *, trials_count: int = 1) -> None:
        with self._lock:
            next_exp = self._consumption.experiments_executed + max(1, trials_count)
            self._consumption = self._consumption.model_copy(
                update={"experiments_executed": next_exp}
            )

    def authorize_a2_allowance(
        self,
        *,
        proposal: AllowanceProposal,
        run_id: RunId,
        request_id: RequestId,
        correlation_id: CorrelationId,
        deadline: DeadlineManager,
        task_id: TaskId | None = None,
        is_top_up: bool = False,
        existing_model_families: Sequence[str] = (),
    ) -> PlanGenerationRequest:
        """Authorize Option A A2 generation allowance under A1 budget & deadline ceilings."""
        with self._lock:
            if is_top_up and self._consumption.top_ups_used >= self._policy.max_top_ups:
                raise AgentError(
                    make_agent_error(
                        AgentErrorCode.TOP_UP_EXHAUSTED,
                        "Option A allows at most one A1-authorized top-up per run",
                        category=ErrorCategory.RESOURCE,
                        run_id=run_id,
                        correlation_id=correlation_id,
                    )
                )
            rem_cands = self.remaining_candidates()
            rem_llm = self.remaining_llm_calls()
            rem_secs = deadline.remaining_run_seconds()
            if rem_cands <= 0 or rem_llm <= 0 or rem_secs <= 0.0:
                raise AgentError(
                    make_agent_error(
                        AgentErrorCode.BUDGET_EXCEEDED,
                        "Authoritative A1 budget exhausted before A2 authorization",
                        category=ErrorCategory.RESOURCE,
                        run_id=run_id,
                        correlation_id=correlation_id,
                    )
                )
            authorized = min(proposal.proposed_allowance, rem_cands, 6)
            if authorized <= 0:
                raise AgentError(
                    make_agent_error(
                        AgentErrorCode.BUDGET_EXCEEDED,
                        "A3 proposed zero plan allowance",
                        category=ErrorCategory.RESOURCE,
                        run_id=run_id,
                        correlation_id=correlation_id,
                    )
                )
            if is_top_up:
                self._consumption = self._consumption.model_copy(
                    update={"top_ups_used": self._consumption.top_ups_used + 1}
                )
            return PlanGenerationRequest(
                run_id=run_id,
                task_id=task_id,
                request_id=request_id,
                correlation_id=correlation_id,
                authorized_allowance=authorized,
                a1_approval_id=f"a1_plan_{uuid.uuid4().hex[:10]}",
                budget_reference=BudgetReference(
                    budget_id=self._policy.budget_id,
                    deadline_at=deadline.run_deadline,
                    timeout_seconds=min(self._policy.task_timeout_seconds, rem_secs),
                    max_candidates=rem_cands,
                    max_trials=max(1, self.remaining_experiments()),
                ),
                is_top_up=is_top_up,
                existing_model_families=tuple(existing_model_families),
            )

    def authorize_top_up(
        self,
        recommendation: TopUpRecommendation,
        *,
        run_id: RunId,
        request_id: RequestId,
        correlation_id: CorrelationId,
        deadline: DeadlineManager,
        existing_model_families: Sequence[str] = (),
    ) -> PlanGenerationRequest:
        """Authorize at most one bounded Option A top-up proposed by A3."""
        if not recommendation.recommended or recommendation.additional_allowance <= 0:
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.DISPATCH_REJECTED,
                    "Top-up was not recommended by A3",
                    category=ErrorCategory.VALIDATION,
                    run_id=run_id,
                    correlation_id=correlation_id,
                )
            )
        proposal = AllowanceProposal(
            policy_version="a1-topup",
            proposed_allowance=recommendation.additional_allowance,
            min_bound=1,
            max_bound=recommendation.additional_allowance,
            can_proceed=True,
            reasons=(recommendation.reason,),
        )
        return self.authorize_a2_allowance(
            proposal=proposal,
            run_id=run_id,
            request_id=request_id,
            correlation_id=correlation_id,
            deadline=deadline,
            is_top_up=True,
            existing_model_families=existing_model_families,
        )

    def validate_a3_allocations(
        self,
        allocations: Sequence[CandidateAllocation],
        *,
        deadline: DeadlineManager,
    ) -> None:
        """Ensure A3 candidate allocations never exceed A1 global limits."""
        with self._lock:
            if len(allocations) > self.remaining_candidates():
                raise AgentError(
                    make_agent_error(
                        AgentErrorCode.BUDGET_EXCEEDED,
                        "A3 selected candidate count exceeds A1 remaining candidate ceiling",
                        category=ErrorCategory.RESOURCE,
                    )
                )
            total_trials = sum(a.max_trials for a in allocations)
            if total_trials > self.remaining_experiments():
                raise AgentError(
                    make_agent_error(
                        AgentErrorCode.BUDGET_EXCEEDED,
                        f"A3 allocated trials ({total_trials}) exceed remaining A1 experiment "
                        f"ceiling ({self.remaining_experiments()})",
                        category=ErrorCategory.RESOURCE,
                    )
                )
            rem_secs = deadline.remaining_run_seconds()
            total_timeout = sum(a.timeout_seconds for a in allocations)
            if total_timeout > rem_secs + 1.0:
                raise AgentError(
                    make_agent_error(
                        AgentErrorCode.BUDGET_EXCEEDED,
                        f"A3 allocated timeout ({total_timeout:.1f}s) exceeds remaining run time "
                        f"({rem_secs:.1f}s)",
                        category=ErrorCategory.RESOURCE,
                    )
                )
            self._consumption = self._consumption.model_copy(
                update={
                    "candidates_dispatched": self._consumption.candidates_dispatched
                    + len(allocations)
                }
            )

    def authorize_a4_revision(self, *, run_id: RunId, correlation_id: CorrelationId) -> int:
        """Authorize one A4 revision step against global A1 revision limit."""
        with self._lock:
            if self._consumption.revisions_used >= self._policy.max_revisions:
                raise AgentError(
                    make_agent_error(
                        AgentErrorCode.REPLAN_LIMIT_EXCEEDED,
                        f"A1 global revision ceiling ({self._policy.max_revisions}) exhausted",
                        category=ErrorCategory.RESOURCE,
                        run_id=run_id,
                        correlation_id=correlation_id,
                    )
                )
            next_rev = self._consumption.revisions_used + 1
            self._consumption = self._consumption.model_copy(
                update={"revisions_used": next_rev}
            )
            return next_rev


def resolve_terminal_run_state(
    *,
    cancelled: bool,
    timed_out: bool,
    succeeded_count: int,
    failed_count: int,
    warnings: Sequence[str],
    fatal_error: ErrorInfo | None,
) -> RunState:
    """Resolve distinct A1 terminal outcome from candidate & lifecycle evidence."""
    if cancelled:
        return RunState.CANCELLED
    if timed_out and succeeded_count == 0:
        return RunState.TIMED_OUT
    if timed_out and succeeded_count > 0:
        return RunState.COMPLETED_WITH_WARNINGS
    if fatal_error is not None and succeeded_count == 0:
        return RunState.FAILED
    if succeeded_count == 0:
        return RunState.FAILED
    if failed_count > 0 or warnings or fatal_error is not None:
        return RunState.COMPLETED_WITH_WARNINGS
    return RunState.COMPLETED
