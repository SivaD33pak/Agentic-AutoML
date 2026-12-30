"""Tests for F2.3 — Bounded retry, deadlines, concurrency, queue, and context (XIV-12)."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from agentic_automl.contracts import BudgetReference
from agentic_automl.llm import (
    GenerationOverrides,
    HttpResponse,
    InferenceRequest,
    InferenceStatus,
    LLMErrorCode,
    LLMMessage,
    LLMSettings,
    MessageRole,
    OllamaProvider,
    ResponseFormatMode,
    StructuredOutputSpec,
)


def _req(
    *,
    req_id: str = "req_001",
    prompt: str = "Return ok.",
    budget: BudgetReference | None = None,
    overrides: GenerationOverrides | None = None,
) -> InferenceRequest:
    return InferenceRequest(
        request_id=req_id,
        run_id="run_001",
        correlation_id="corr_001",
        requester="A2.planner",
        messages=(LLMMessage(role=MessageRole.USER, content=prompt),),
        response_format=StructuredOutputSpec(mode=ResponseFormatMode.TEXT),
        budget=budget,
        generation_overrides=overrides,
    )


class _FlakyTransport:
    def __init__(self, chat_actions: list[Any]) -> None:
        self._actions = list(chat_actions)
        self.chat_calls = 0

    def request(
        self,
        method: str,
        url: str,
        *,
        payload: Mapping[str, Any] | None = None,
        timeout_seconds: float,
    ) -> HttpResponse:
        if url.endswith("/api/tags"):
            return HttpResponse(200, json.dumps({"models": [{"name": "qwen2.5:3b"}]}))
        if url.endswith("/api/version"):
            return HttpResponse(200, json.dumps({"version": "0.40.21"}))
        if url.endswith("/api/chat"):
            self.chat_calls += 1
            action = self._actions.pop(0)
            if isinstance(action, Exception):
                raise action
            return action
        raise AssertionError(url)


@pytest.mark.unit
def test_transient_failure_retries_at_most_once_and_non_transient_never_retries() -> None:
    settings = LLMSettings(max_retries=1, retry_backoff_seconds=0.0)

    # 1 transient timeout followed by success -> succeeds on attempt 2.
    recovering = _FlakyTransport(
        [
            TimeoutError("read timed out"),
            HttpResponse(200, json.dumps({"done": True, "message": {"content": "ok"}})),
        ]
    )
    resp_ok = OllamaProvider(settings, transport=recovering).infer(_req())
    assert resp_ok.status == InferenceStatus.SUCCEEDED
    assert resp_ok.attempts == 2
    assert resp_ok.retried is True

    # 2 consecutive 503s -> stops after 2 attempts (max 1 retry).
    exhausted = _FlakyTransport(
        [
            HttpResponse(503, "busy"),
            HttpResponse(503, "still busy"),
            HttpResponse(200, json.dumps({"done": True, "message": {"content": "unused"}})),
        ]
    )
    resp_fail = OllamaProvider(settings, transport=exhausted).infer(_req())
    assert resp_fail.status == InferenceStatus.FAILED
    assert resp_fail.attempts == 2
    assert resp_fail.retried is True
    assert resp_fail.error is not None
    assert resp_fail.error.code == LLMErrorCode.PROVIDER_INTERNAL_ERROR.value
    assert exhausted.chat_calls == 2

    # Non-transient 404 model missing -> 0 retries.
    not_found = _FlakyTransport([HttpResponse(404, "model not found")])
    resp_404 = OllamaProvider(settings, transport=not_found).infer(_req())
    assert resp_404.status == InferenceStatus.FAILED
    assert resp_404.attempts == 1
    assert resp_404.retried is False
    assert resp_404.error is not None
    assert resp_404.error.code == LLMErrorCode.MODEL_UNAVAILABLE.value


@pytest.mark.unit
def test_oversized_context_and_out_of_range_overrides_fail_before_provider() -> None:
    settings = LLMSettings(
        context_window_tokens=512,
        default_max_output_tokens=256,
        min_temperature=0.0,
        max_temperature=0.8,
        max_output_tokens_limit=300,
    )
    transport = _FlakyTransport([])
    provider = OllamaProvider(settings, transport=transport)

    oversized = _req(prompt="x" * 2000)
    resp_ctx = provider.infer(oversized)
    assert resp_ctx.status == InferenceStatus.FAILED
    assert resp_ctx.attempts == 0
    assert resp_ctx.error is not None
    assert resp_ctx.error.code == LLMErrorCode.CONTEXT_WINDOW_EXCEEDED.value
    assert transport.chat_calls == 0

    bad_temp = _req(overrides=GenerationOverrides(temperature=1.2))
    resp_temp = provider.infer(bad_temp)
    assert resp_temp.status == InferenceStatus.FAILED
    assert resp_temp.error is not None
    assert resp_temp.error.code == LLMErrorCode.INVALID_REQUEST.value
    assert transport.chat_calls == 0


@pytest.mark.unit
def test_caller_deadline_blocks_expired_or_insufficient_retry_budget() -> None:
    settings = LLMSettings(max_retries=1, retry_backoff_seconds=0.5)
    transport = _FlakyTransport([urllib.error.URLError("reset")])
    provider = OllamaProvider(settings, transport=transport)

    expired = _req(
        budget=BudgetReference(
            budget_id="b_expired",
            deadline_at=datetime.now(UTC) - timedelta(seconds=1),
        )
    )
    resp_expired = provider.infer(expired)
    assert resp_expired.status == InferenceStatus.FAILED
    assert resp_expired.error is not None
    assert resp_expired.error.code == LLMErrorCode.DEADLINE_EXCEEDED.value
    assert transport.chat_calls == 0

    # Remaining deadline too short for 0.5s backoff + retry.
    tight = _req(
        budget=BudgetReference(
            budget_id="b_tight",
            deadline_at=datetime.now(UTC) + timedelta(milliseconds=150),
        )
    )
    resp_tight = provider.infer(tight)
    assert resp_tight.status == InferenceStatus.FAILED
    assert resp_tight.error is not None
    assert resp_tight.error.code == LLMErrorCode.DEADLINE_EXCEEDED.value


@pytest.mark.unit
@pytest.mark.slow
def test_bounded_concurrency_and_queue_saturation_reject_excess_requests() -> None:
    entered = threading.Event()
    release = threading.Event()

    class _BlockingTransport:
        def request(self, method, url, *, payload=None, timeout_seconds=5.0):
            if url.endswith("/api/tags"):
                return HttpResponse(200, json.dumps({"models": [{"name": "qwen2.5:3b"}]}))
            if url.endswith("/api/version"):
                return HttpResponse(200, json.dumps({"version": "0.40.21"}))
            entered.set()
            release.wait(timeout=2.0)
            return HttpResponse(200, json.dumps({"done": True, "message": {"content": "done"}}))

    settings = LLMSettings(
        max_concurrent_requests=1,
        max_queue_size=1,
        queue_wait_timeout_seconds=2.0,
    )
    provider = OllamaProvider(settings, transport=_BlockingTransport())
    # Pre-warm readiness so the blocking thread enters /api/chat directly.
    assert provider.check_readiness().is_ready is True

    results: dict[str, Any] = {}

    def run_call(req_id: str) -> None:
        results[req_id] = provider.infer(_req(req_id=req_id))

    t1 = threading.Thread(target=run_call, args=("req_active",))
    t1.start()
    assert entered.wait(timeout=1.5)

    # Occupy the single queue slot (max_queue_size=1).
    t2 = threading.Thread(target=run_call, args=("req_queued",))
    t2.start()
    deadline = time.monotonic() + 1.0
    while provider._gate.waiting_count < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert provider._gate.waiting_count == 1

    # Third concurrent request exceeds queue capacity and is rejected immediately.
    rejected = provider.infer(_req(req_id="req_overflow"))
    assert rejected.status == InferenceStatus.FAILED
    assert rejected.error is not None
    assert rejected.error.code == LLMErrorCode.CAPACITY_EXCEEDED.value

    release.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    assert results["req_active"].status == InferenceStatus.SUCCEEDED
    assert results["req_queued"].status == InferenceStatus.SUCCEEDED
