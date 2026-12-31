"""A1.1 — Hybrid agent/service registry, compatibility-checked fallback & dispatcher."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable, Sequence
from typing import TypeVar

from agentic_automl.agents.errors import AgentError, AgentErrorCode, make_agent_error
from agentic_automl.agents.orchestration_schemas import (
    CapabilityKind,
    DispatchAuthorization,
    ServiceCapabilityEntry,
    TrustClass,
)
from agentic_automl.contracts import CorrelationId, ErrorCategory, RunId, TaskId

T = TypeVar("T")


def _major_version(version: str) -> str:
    return version.strip().split(".", 1)[0]


def check_fallback_compatibility(
    primary: ServiceCapabilityEntry,
    candidate: ServiceCapabilityEntry,
) -> tuple[bool, str]:
    """Verify strict A1.1 compatibility before allowing fallback to another service."""
    if not candidate.available:
        return False, f"Fallback service '{candidate.service_id}' is marked unavailable"
    if candidate.capability != primary.capability:
        return (
            False,
            f"Capability mismatch ('{candidate.capability}' != '{primary.capability}')",
        )
    if _major_version(candidate.contract_version) != _major_version(primary.contract_version):
        return (
            False,
            f"Contract major version mismatch ('{candidate.contract_version}' vs "
            f"'{primary.contract_version}')",
        )
    # LLMs can NEVER replace deterministic security, validation, state, or sandbox execution.
    if primary.trust_class in {
        TrustClass.DETERMINISTIC_CORE,
        TrustClass.SANDBOXED_EXECUTION,
    } and candidate.trust_class == TrustClass.LLM_REASONING:
        return (
            False,
            "LLM reasoning service cannot act as fallback for deterministic/sandboxed control",
        )
    if (
        primary.trust_class == TrustClass.SANDBOXED_EXECUTION
        and candidate.trust_class != TrustClass.SANDBOXED_EXECUTION
    ):
        return False, "Sandboxed execution cannot fall back to unsandboxed execution"
    if not primary.permissions.issubset(candidate.permissions):
        missing = sorted(primary.permissions - candidate.permissions)
        return False, f"Fallback lacks required permissions: {missing}"
    if candidate.estimated_memory_mb > primary.estimated_memory_mb * 2:
        return (
            False,
            f"Fallback memory footprint ({candidate.estimated_memory_mb}MB) exceeds resource bound",
        )
    return True, "Compatible fallback verified"


class AgentServiceRegistry:
    """Thread-safe hybrid registry of LLM agents and deterministic domain services."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[str, ServiceCapabilityEntry] = {}

    def register(self, entry: ServiceCapabilityEntry) -> None:
        with self._lock:
            existing = self._entries.get(entry.service_id)
            if existing is not None and existing != entry:
                raise AgentError(
                    make_agent_error(
                        AgentErrorCode.DISPATCH_REJECTED,
                        f"Service '{entry.service_id}' is already registered with "
                        "conflicting metadata",
                        category=ErrorCategory.CONFIGURATION,
                    )
                )
            self._entries[entry.service_id] = entry

    def set_availability(self, service_id: str, available: bool) -> None:
        with self._lock:
            if service_id not in self._entries:
                raise AgentError(
                    make_agent_error(
                        AgentErrorCode.DISPATCH_REJECTED,
                        f"Unknown service '{service_id}'",
                        category=ErrorCategory.CONFIGURATION,
                    )
                )
            self._entries[service_id] = self._entries[service_id].model_copy(
                update={"available": available}
            )

    def get(self, service_id: str) -> ServiceCapabilityEntry:
        with self._lock:
            if service_id not in self._entries:
                raise AgentError(
                    make_agent_error(
                        AgentErrorCode.DISPATCH_REJECTED,
                        f"Service '{service_id}' is not registered in A1 registry",
                        category=ErrorCategory.CONFIGURATION,
                    )
                )
            return self._entries[service_id]

    def discover_by_capability(self, capability: str) -> tuple[ServiceCapabilityEntry, ...]:
        with self._lock:
            return tuple(
                e for e in self._entries.values() if e.capability == capability
            )

    def list_all(self) -> tuple[ServiceCapabilityEntry, ...]:
        with self._lock:
            return tuple(self._entries.values())


def build_default_service_registry() -> AgentServiceRegistry:
    """Create A1 registry populated with standard AutoML MVP agents and domain services."""
    reg = AgentServiceRegistry()
    defaults = (
        ServiceCapabilityEntry(
            service_id="d1_intake",
            capability="dataset_intake",
            kind=CapabilityKind.DETERMINISTIC_SERVICE,
            contract_schema="d1.dataset_record",
            trust_class=TrustClass.DETERMINISTIC_CORE,
            permissions=frozenset({"read_workspace", "write_datasets"}),
            description="D1 CSV intake, versioning, leases & deletion orchestration",
        ),
        ServiceCapabilityEntry(
            service_id="d2_profiler",
            capability="dataset_profiling",
            kind=CapabilityKind.DETERMINISTIC_SERVICE,
            contract_schema="d2.dataset_profile",
            trust_class=TrustClass.DETERMINISTIC_CORE,
            permissions=frozenset({"read_datasets"}),
            description="D2 deterministic read-only profiling & leakage warnings",
        ),
        ServiceCapabilityEntry(
            service_id="d3_task_analyzer",
            capability="task_understanding",
            kind=CapabilityKind.DETERMINISTIC_SERVICE,
            contract_schema="d3.task_understanding",
            trust_class=TrustClass.DETERMINISTIC_CORE,
            permissions=frozenset({"read_profile"}),
            description="D3 task classification, complexity & readiness gate",
        ),
        ServiceCapabilityEntry(
            service_id="d4_privacy",
            capability="privacy_control",
            kind=CapabilityKind.DETERMINISTIC_SERVICE,
            contract_schema="d4.privacy_assessment",
            trust_class=TrustClass.DETERMINISTIC_CORE,
            permissions=frozenset({"read_datasets", "write_privacy"}),
            description="D4 PII detection, mapping store & local-only sanitization",
        ),
        ServiceCapabilityEntry(
            service_id="a2_planner",
            capability="plan_generation",
            kind=CapabilityKind.LLM_AGENT,
            contract_schema="a2.plan_handoff",
            trust_class=TrustClass.LLM_REASONING,
            permissions=frozenset({"read_sanitized_context"}),
            fallback_service_id="a2_deterministic_planner",
            description="A2 LLM-backed dataset-grounded experiment plan generator",
        ),
        ServiceCapabilityEntry(
            service_id="a2_deterministic_planner",
            capability="plan_generation",
            kind=CapabilityKind.DETERMINISTIC_SERVICE,
            contract_schema="a2.plan_handoff",
            trust_class=TrustClass.DETERMINISTIC_CORE,
            permissions=frozenset({"read_sanitized_context"}),
            description="A2 deterministic dataset-grounded fallback strategy generator",
        ),
        ServiceCapabilityEntry(
            service_id="a3_selector",
            capability="candidate_selection",
            kind=CapabilityKind.DETERMINISTIC_SERVICE,
            contract_schema="a3.candidate_selection",
            trust_class=TrustClass.DETERMINISTIC_CORE,
            permissions=frozenset({"read_plans"}),
            description="A3 adaptive candidate budgeting, diversity & equal-then-adjust",
        ),
        ServiceCapabilityEntry(
            service_id="a4_reviser",
            capability="feedback_revision",
            kind=CapabilityKind.DETERMINISTIC_SERVICE,
            contract_schema="a4.revision_proposal",
            trust_class=TrustClass.DETERMINISTIC_CORE,
            permissions=frozenset({"read_outcomes"}),
            description="A4 failure diagnosis & bounded two-path revision proposals",
        ),
        ServiceCapabilityEntry(
            service_id="p4_m1_training",
            capability="candidate_training",
            kind=CapabilityKind.DETERMINISTIC_SERVICE,
            contract_schema="m1.training_result",
            trust_class=TrustClass.SANDBOXED_EXECUTION,
            permissions=frozenset({"run_sandbox", "read_datasets"}),
            max_concurrency=2,
            estimated_memory_mb=1024,
            description="P4/M1 Option A sandboxed training & validation execution",
        ),
        ServiceCapabilityEntry(
            service_id="m2_hpo",
            capability="hyperparameter_optimization",
            kind=CapabilityKind.DETERMINISTIC_SERVICE,
            contract_schema="m2.hpo_summary",
            trust_class=TrustClass.SANDBOXED_EXECUTION,
            permissions=frozenset({"run_sandbox", "read_datasets"}),
            estimated_memory_mb=1024,
            description="M2 bounded Optuna HPO executing trials via P4/M1",
        ),
        ServiceCapabilityEntry(
            service_id="m3_selector",
            capability="model_selection",
            kind=CapabilityKind.DETERMINISTIC_SERVICE,
            contract_schema="m3.selection_record",
            trust_class=TrustClass.DETERMINISTIC_CORE,
            permissions=frozenset({"authorize_final_test"}),
            description="M3 deterministic comparison, winner lock & final-test gate",
        ),
        ServiceCapabilityEntry(
            service_id="m5_reporter",
            capability="report_generation",
            kind=CapabilityKind.DETERMINISTIC_SERVICE,
            contract_schema="m5.experiment_report",
            trust_class=TrustClass.DETERMINISTIC_CORE,
            permissions=frozenset({"read_results", "write_reports"}),
            description="M5 provenance-checked HTML & JSON experiment reporting",
        ),
    )
    for entry in defaults:
        reg.register(entry)
    return reg


class DependencyAwareDispatcher:
    """A1.1 dependency-aware, concurrency-bounded, idempotent task dispatcher."""

    def __init__(
        self,
        registry: AgentServiceRegistry,
        *,
        max_concurrent_tasks: int = 2,
    ) -> None:
        self._registry = registry
        self._max_concurrent = max_concurrent_tasks
        self._semaphore = threading.BoundedSemaphore(max_concurrent_tasks)
        self._lock = threading.RLock()
        self._completed_tasks: dict[str, set[str]] = {}
        self._idempotency_cache: dict[str, DispatchAuthorization] = {}
        self._active_count = 0

    @property
    def active_count(self) -> int:
        with self._lock:
            return self._active_count

    def mark_task_completed(self, run_id: RunId, task_id: TaskId) -> None:
        with self._lock:
            self._completed_tasks.setdefault(run_id, set()).add(task_id)

    def completed_tasks(self, run_id: RunId) -> frozenset[str]:
        with self._lock:
            return frozenset(self._completed_tasks.get(run_id, set()))

    def authorize_dispatch(
        self,
        *,
        run_id: RunId,
        correlation_id: CorrelationId,
        task_id: TaskId,
        service_id: str,
        dependencies: Sequence[TaskId] = (),
        idempotency_key: str | None = None,
        a1_authorized: bool = True,
        allow_fallback: bool = True,
    ) -> DispatchAuthorization:
        """Validate A1 authorization, dependencies, idempotency, and compatible fallback."""
        if not a1_authorized:
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.UNAUTHORIZED_MUTATION,
                    "Only A1-authorized requests may dispatch workflow tasks",
                    category=ErrorCategory.VALIDATION,
                    run_id=run_id,
                    task_id=task_id,
                    correlation_id=correlation_id,
                )
            )

        idem = idempotency_key or f"{run_id}:{task_id}"
        with self._lock:
            cached = self._idempotency_cache.get(idem)
            if cached is not None:
                return cached

            done_set = self._completed_tasks.get(run_id, set())
            missing_deps = [dep for dep in dependencies if dep not in done_set]
            if missing_deps:
                raise AgentError(
                    make_agent_error(
                        AgentErrorCode.DEPENDENCY_UNSATISFIED,
                        f"Cannot dispatch '{task_id}'; unsatisfied dependencies: {missing_deps}",
                        category=ErrorCategory.VALIDATION,
                        run_id=run_id,
                        task_id=task_id,
                        correlation_id=correlation_id,
                        details={"missing_dependencies": missing_deps},
                    )
                )

            primary = self._registry.get(service_id)
            effective_id = primary.service_id
            used_fallback = False
            fallback_reason: str | None = None

            if not primary.available:
                if not allow_fallback or primary.fallback_service_id is None:
                    raise AgentError(
                        make_agent_error(
                            AgentErrorCode.DISPATCH_REJECTED,
                            f"Service '{service_id}' is unavailable and has no compatible fallback",
                            category=ErrorCategory.PROVIDER,
                            run_id=run_id,
                            task_id=task_id,
                            correlation_id=correlation_id,
                        )
                    )
                fb_entry = self._registry.get(primary.fallback_service_id)
                ok, reason = check_fallback_compatibility(primary, fb_entry)
                if not ok:
                    raise AgentError(
                        make_agent_error(
                            AgentErrorCode.FALLBACK_INCOMPATIBLE,
                            f"Fallback rejected for '{service_id}': {reason}",
                            category=ErrorCategory.CONTRACT,
                            run_id=run_id,
                            task_id=task_id,
                            correlation_id=correlation_id,
                        )
                    )
                effective_id = fb_entry.service_id
                used_fallback = True
                fallback_reason = reason

            auth_rec = DispatchAuthorization(
                task_id=task_id,
                run_id=run_id,
                idempotency_key=idem,
                requested_service_id=service_id,
                effective_service_id=effective_id,
                used_fallback=used_fallback,
                fallback_reason=fallback_reason,
                dependencies_satisfied=tuple(dependencies),
                a1_approval_id=f"a1_disp_{uuid.uuid4().hex[:10]}",
            )
            self._idempotency_cache[idem] = auth_rec
            return auth_rec

    def dispatch(
        self,
        *,
        run_id: RunId,
        correlation_id: CorrelationId,
        task_id: TaskId,
        service_id: str,
        fn: Callable[[], T],
        dependencies: Sequence[TaskId] = (),
        idempotency_key: str | None = None,
        a1_authorized: bool = True,
        allow_fallback: bool = True,
        acquire_timeout_seconds: float = 5.0,
    ) -> tuple[DispatchAuthorization, T]:
        """Authorize and execute a task within bounded concurrency, tracking completion."""
        auth_rec = self.authorize_dispatch(
            run_id=run_id,
            correlation_id=correlation_id,
            task_id=task_id,
            service_id=service_id,
            dependencies=dependencies,
            idempotency_key=idempotency_key,
            a1_authorized=a1_authorized,
            allow_fallback=allow_fallback,
        )
        acquired = self._semaphore.acquire(timeout=acquire_timeout_seconds)
        if not acquired:
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.CONCURRENCY_EXCEEDED,
                    f"Bounded concurrency limit ({self._max_concurrent}) reached for '{task_id}'",
                    category=ErrorCategory.RESOURCE,
                    retryable=True,
                    run_id=run_id,
                    task_id=task_id,
                    correlation_id=correlation_id,
                )
            )
        with self._lock:
            self._active_count += 1
        try:
            result = fn()
            self.mark_task_completed(run_id, task_id)
            return auth_rec, result
        finally:
            with self._lock:
                self._active_count = max(0, self._active_count - 1)
            self._semaphore.release()
