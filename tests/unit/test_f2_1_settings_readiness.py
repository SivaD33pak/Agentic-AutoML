"""Tests for F2.1 — LLM settings, loopback policy, and non-blocking readiness (XIV-10)."""

from __future__ import annotations

import json
import urllib.error
from collections.abc import Mapping
from typing import Any

import pytest
from pydantic import ValidationError

from agentic_automl.config import ConfigurationError, SettingsRegistry
from agentic_automl.llm import (
    HttpResponse,
    LLMErrorCode,
    LLMSettings,
    ModelAvailability,
    OllamaProvider,
    RuntimeStatus,
    check_startup_llm_readiness,
)


class _FakeTransport:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[tuple[str, str, Mapping[str, Any] | None]] = []

    def request(
        self,
        method: str,
        url: str,
        *,
        payload: Mapping[str, Any] | None = None,
        timeout_seconds: float,
    ) -> HttpResponse:
        self.calls.append((method, url, payload))
        return self._handler(method, url, payload, timeout_seconds)


@pytest.mark.unit
def test_llm_settings_compose_with_f1_and_enforce_loopback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AGENTIC_AUTOML_LLM_MODEL_NAME", "qwen2.5:3b")
    monkeypatch.setenv("AGENTIC_AUTOML_LLM_ENDPOINT", "http://localhost:11434/")
    monkeypatch.setenv("AGENTIC_AUTOML_LLM_MAX_CONCURRENT_REQUESTS", "2")

    registry = SettingsRegistry()
    registry.register("llm", LLMSettings)
    composed = registry.load()
    llm_cfg = composed.get_domain("llm", LLMSettings)
    assert llm_cfg.endpoint == "http://localhost:11434"
    assert llm_cfg.model_name == "qwen2.5:3b"
    assert llm_cfg.max_concurrent_requests == 2

    for bad_endpoint in (
        "https://api.openai.com/v1",
        "http://192.168.1.50:11434",
        "http://0.0.0.0:11434",
        "http://user:pass@127.0.0.1:11434",
        "ftp://127.0.0.1:11434",
    ):
        with pytest.raises(ValidationError):
            LLMSettings(endpoint=bad_endpoint)

    with pytest.raises(ConfigurationError):
        registry.load(domain_overrides={"llm": {"endpoint": "http://example.com:11434"}})

    with pytest.raises(ValidationError):
        LLMSettings(default_temperature=1.5, max_temperature=1.0)


@pytest.mark.unit
def test_readiness_distinguishes_runtime_unavailable_model_missing_and_ready() -> None:
    settings = LLMSettings(model_name="qwen2.5:3b", readiness_cache_ttl_seconds=60.0)

    def unreachable_handler(method, url, payload, timeout):
        raise urllib.error.URLError("Connection refused")

    down_transport = _FakeTransport(unreachable_handler)
    down_report = check_startup_llm_readiness(settings, transport=down_transport)
    assert down_report.is_ready is False
    assert down_report.runtime_status == RuntimeStatus.UNAVAILABLE
    assert down_report.model_availability == ModelAvailability.UNKNOWN
    assert down_report.error is not None
    assert down_report.error.code == LLMErrorCode.RUNTIME_UNAVAILABLE.value

    def missing_model_handler(method, url, payload, timeout):
        if url.endswith("/api/tags"):
            return HttpResponse(200, json.dumps({"models": [{"name": "llama3.2:1b"}]}))
        return HttpResponse(200, json.dumps({"version": "0.40.21"}))

    missing_transport = _FakeTransport(missing_model_handler)
    missing_report = check_startup_llm_readiness(settings, transport=missing_transport)
    assert missing_report.is_ready is False
    assert missing_report.runtime_status == RuntimeStatus.AVAILABLE
    assert missing_report.model_availability == ModelAvailability.MISSING
    assert missing_report.available_models == ("llama3.2:1b",)
    assert missing_report.error is not None
    assert missing_report.error.code == LLMErrorCode.MODEL_UNAVAILABLE.value
    # Must never call /api/pull automatically.
    assert all("/api/pull" not in url for _, url, _ in missing_transport.calls)

    def ready_handler(method, url, payload, timeout):
        if url.endswith("/api/tags"):
            return HttpResponse(
                200,
                json.dumps({"models": [{"name": "qwen2.5:3b", "digest": "sha256:abc123"}]}),
            )
        return HttpResponse(200, json.dumps({"version": "0.40.21"}))

    ready_transport = _FakeTransport(ready_handler)
    provider = OllamaProvider(settings, transport=ready_transport)
    first = provider.check_readiness()
    second = provider.check_readiness()
    assert first.is_ready is True
    assert first.runtime_version == "0.40.21"
    assert first.model_digest == "sha256:abc123"
    assert second == first
    # Cached hit does not re-probe /api/tags.
    assert sum(1 for _, u, _ in ready_transport.calls if u.endswith("/api/tags")) == 1

    provider.invalidate_readiness_cache()
    provider.check_readiness()
    assert sum(1 for _, u, _ in ready_transport.calls if u.endswith("/api/tags")) == 2
