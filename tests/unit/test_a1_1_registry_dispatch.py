"""Tests for A1.1 — Agent Registry & Dependency-Aware Dispatch (XIV-48)."""

from __future__ import annotations

import threading
import time

import pytest

from agentic_automl.agents import (
    AgentError,
    AgentErrorCode,
    AgentServiceRegistry,
    CapabilityKind,
    DependencyAwareDispatcher,
    ServiceCapabilityEntry,
    TrustClass,
    build_default_service_registry,
    check_fallback_compatibility,
)


@pytest.mark.unit
def test_registry_discovery_and_conflict_rejection() -> None:
    reg = build_default_service_registry()
    planners = reg.discover_by_capability("plan_generation")
    assert {p.service_id for p in planners} == {"a2_planner", "a2_deterministic_planner"}

    with pytest.raises(AgentError) as exc:
        reg.register(
            ServiceCapabilityEntry(
                service_id="a2_planner",
                capability="other",
                kind=CapabilityKind.DETERMINISTIC_SERVICE,
                contract_schema="other.schema",
                trust_class=TrustClass.DETERMINISTIC_CORE,
                description="Conflicting duplicate",
            )
        )
    assert exc.value.error_info.code == AgentErrorCode.DISPATCH_REJECTED.value


@pytest.mark.unit
def test_dependency_order_and_idempotent_dispatch() -> None:
    reg = build_default_service_registry()
    dispatcher = DependencyAwareDispatcher(reg, max_concurrent_tasks=2)

    with pytest.raises(AgentError) as dep_exc:
        dispatcher.authorize_dispatch(
            run_id="run_a11_001",
            correlation_id="corr_a11_001",
            task_id="task_select",
            service_id="a3_selector",
            dependencies=("task_plan",),
        )
    assert dep_exc.value.error_info.code == AgentErrorCode.DEPENDENCY_UNSATISFIED.value

    auth1, out1 = dispatcher.dispatch(
        run_id="run_a11_001",
        correlation_id="corr_a11_001",
        task_id="task_plan",
        service_id="a2_planner",
        fn=lambda: "planned",
        idempotency_key="idem_plan_1",
    )
    assert out1 == "planned"
    auth_dup = dispatcher.authorize_dispatch(
        run_id="run_a11_001",
        correlation_id="corr_a11_001",
        task_id="task_plan",
        service_id="a2_planner",
        idempotency_key="idem_plan_1",
    )
    assert auth_dup.a1_approval_id == auth1.a1_approval_id

    auth2, out2 = dispatcher.dispatch(
        run_id="run_a11_001",
        correlation_id="corr_a11_001",
        task_id="task_select",
        service_id="a3_selector",
        dependencies=("task_plan",),
        fn=lambda: "selected",
    )
    assert out2 == "selected"
    assert auth2.dependencies_satisfied == ("task_plan",)


@pytest.mark.unit
def test_unauthorized_dispatch_and_concurrency_bound() -> None:
    reg = build_default_service_registry()
    dispatcher = DependencyAwareDispatcher(reg, max_concurrent_tasks=1)

    with pytest.raises(AgentError) as exc:
        dispatcher.authorize_dispatch(
            run_id="run_a11_002",
            correlation_id="corr_a11_002",
            task_id="task_1",
            service_id="a3_selector",
            a1_authorized=False,
        )
    assert exc.value.error_info.code == AgentErrorCode.UNAUTHORIZED_MUTATION.value

    entered = threading.Event()
    release = threading.Event()

    def _hold() -> str:
        entered.set()
        release.wait(timeout=2.0)
        return "held"

    t = threading.Thread(
        target=dispatcher.dispatch,
        kwargs={
            "run_id": "run_a11_002",
            "correlation_id": "corr_a11_002",
            "task_id": "task_hold",
            "service_id": "a3_selector",
            "fn": _hold,
        },
    )
    t.start()
    assert entered.wait(timeout=2.0)
    try:
        with pytest.raises(AgentError) as conc_exc:
            dispatcher.dispatch(
                run_id="run_a11_002",
                correlation_id="corr_a11_002",
                task_id="task_second",
                service_id="a3_selector",
                fn=lambda: "second",
                acquire_timeout_seconds=0.05,
            )
        assert conc_exc.value.error_info.code == AgentErrorCode.CONCURRENCY_EXCEEDED.value
    finally:
        release.set()
        t.join(timeout=2.0)
        time.sleep(0.01)


@pytest.mark.unit
def test_compatible_and_incompatible_fallbacks() -> None:
    reg = build_default_service_registry()
    reg.set_availability("a2_planner", False)
    dispatcher = DependencyAwareDispatcher(reg)
    auth = dispatcher.authorize_dispatch(
        run_id="run_a11_003",
        correlation_id="corr_a11_003",
        task_id="task_plan",
        service_id="a2_planner",
    )
    assert auth.used_fallback is True
    assert auth.effective_service_id == "a2_deterministic_planner"

    # LLM service MUST NOT replace deterministic/sandboxed service.
    custom_reg = AgentServiceRegistry()
    det = ServiceCapabilityEntry(
        service_id="det_val",
        capability="validation",
        kind=CapabilityKind.DETERMINISTIC_SERVICE,
        contract_schema="p4.validation",
        contract_version="1.0",
        trust_class=TrustClass.DETERMINISTIC_CORE,
        permissions=frozenset({"validate"}),
        available=False,
        fallback_service_id="llm_fake_val",
        description="Deterministic validator",
    )
    llm_fb = ServiceCapabilityEntry(
        service_id="llm_fake_val",
        capability="validation",
        kind=CapabilityKind.LLM_AGENT,
        contract_schema="p4.validation",
        contract_version="1.0",
        trust_class=TrustClass.LLM_REASONING,
        permissions=frozenset({"validate"}),
        available=True,
        description="Disallowed LLM validator fallback",
    )
    ok, reason = check_fallback_compatibility(det, llm_fb)
    assert ok is False
    assert "LLM reasoning" in reason

    custom_reg.register(det)
    custom_reg.register(llm_fb)
    bad_disp = DependencyAwareDispatcher(custom_reg)
    with pytest.raises(AgentError) as fb_exc:
        bad_disp.authorize_dispatch(
            run_id="run_a11_003",
            correlation_id="corr_a11_003",
            task_id="task_val",
            service_id="det_val",
        )
    assert fb_exc.value.error_info.code == AgentErrorCode.FALLBACK_INCOMPATIBLE.value
