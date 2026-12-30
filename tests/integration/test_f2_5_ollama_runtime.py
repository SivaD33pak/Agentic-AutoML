"""Tests for F2.5 — Non-blocking startup, F1/F3 integration, and live Ollama suite (XIV-14)."""

from __future__ import annotations

import ast
import json
import threading
import urllib.error
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from agentic_automl.config import SettingsRegistry, bootstrap_application
from agentic_automl.contracts import PrivacyDecisionReference
from agentic_automl.llm import (
    HttpResponse,
    InferenceRequest,
    InferenceStatus,
    LLMMessage,
    LLMProvider,
    LLMSettings,
    MessageRole,
    OllamaProvider,
    ResponseFormatMode,
    RuntimeStatus,
    StructuredOutputSpec,
    check_startup_llm_readiness,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LLM_DIR = REPO_ROOT / "src" / "agentic_automl" / "llm"


class _UnavailableTransport:
    def request(
        self,
        method: str,
        url: str,
        *,
        payload: Mapping[str, Any] | None = None,
        timeout_seconds: float,
    ) -> HttpResponse:
        raise urllib.error.URLError("Ollama service stopped")


@pytest.mark.integration
def test_application_bootstrap_succeeds_non_blocking_when_ollama_is_down(tmp_path: Path) -> None:
    registry = SettingsRegistry()
    registry.register("llm", LLMSettings)
    app_ctx = bootstrap_application(
        domain_models=registry.models,
        environment="testing",
        app_overrides={"workspace_root": tmp_path / "ws"},
    )
    llm_settings = app_ctx.config.get_domain("llm", LLMSettings)
    readiness = check_startup_llm_readiness(llm_settings, transport=_UnavailableTransport())
    assert app_ctx.environment.value == "testing"
    assert readiness.runtime_status == RuntimeStatus.UNAVAILABLE
    assert readiness.is_ready is False


@pytest.mark.integration
def test_consumer_interacts_via_shared_llm_provider_interface_only(
    approved_privacy_decision: PrivacyDecisionReference,
) -> None:
    class _MockedEndToEndTransport:
        def request(self, method, url, *, payload=None, timeout_seconds=5.0):
            if url.endswith("/api/tags"):
                return HttpResponse(200, json.dumps({"models": [{"name": "qwen2.5:3b"}]}))
            if url.endswith("/api/version"):
                return HttpResponse(200, json.dumps({"version": "0.40.21"}))
            return HttpResponse(
                200,
                json.dumps(
                    {
                        "model": "qwen2.5:3b",
                        "done": True,
                        "prompt_eval_count": 30,
                        "eval_count": 12,
                        "message": {"content": '{"task_kind": "classification", "ok": true}'},
                    }
                ),
            )

    def agent_step(provider: LLMProvider, privacy_ref: PrivacyDecisionReference) -> str:
        req = InferenceRequest(
            request_id="req_int_001",
            run_id="run_int_001",
            correlation_id="corr_int_001",
            requester="A2.planner",
            messages=(LLMMessage(role=MessageRole.USER, content="Classify task."),),
            response_format=StructuredOutputSpec(
                mode=ResponseFormatMode.JSON_SCHEMA,
                schema_name="a2.task_hint",
                schema_version="1.0",
                json_schema={
                    "type": "object",
                    "required": ["task_kind", "ok"],
                    "properties": {
                        "task_kind": {"type": "string"},
                        "ok": {"type": "boolean"},
                    },
                },
            ),
            contains_dataset_context=True,
            privacy_decision=privacy_ref,
        )
        resp = provider.infer(req)
        assert resp.status == InferenceStatus.SUCCEEDED
        assert resp.parsed_json is not None
        return str(resp.parsed_json["task_kind"])

    provider: LLMProvider = OllamaProvider(LLMSettings(), transport=_MockedEndToEndTransport())
    assert agent_step(provider, approved_privacy_decision) == "classification"


@pytest.mark.integration
def test_urllib_http_transport_round_trip_over_loopback() -> None:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/api/tags":
                payload = json.dumps({"models": [{"name": "qwen2.5:3b", "digest": "d123"}]})
                self.send_response(200)
            elif self.path == "/api/version":
                payload = json.dumps({"version": "0.40.21"})
                self.send_response(200)
            else:
                payload = "{}"
                self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload.encode("utf-8"))

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            payload = json.dumps(
                {
                    "model": "qwen2.5:3b",
                    "done": True,
                    "prompt_eval_count": 10,
                    "eval_count": 5,
                    "message": {"content": '{"status":"ok"}'},
                }
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload.encode("utf-8"))

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        provider = OllamaProvider(LLMSettings(endpoint=f"http://127.0.0.1:{port}"))
        readiness = provider.check_readiness(force_refresh=True)
        assert readiness.is_ready is True
        resp = provider.infer(
            InferenceRequest(
                request_id="req_http_01",
                run_id="run_http_01",
                correlation_id="corr_http_01",
                requester="T2.loopback",
                messages=(LLMMessage(role=MessageRole.USER, content="Ping"),),
                response_format=StructuredOutputSpec(
                    mode=ResponseFormatMode.JSON_OBJECT,
                    schema_name="t2.ping",
                    schema_version="1.0",
                ),
            )
        )
        assert resp.status == InferenceStatus.SUCCEEDED
        assert resp.parsed_json == {"status": "ok"}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


@pytest.mark.integration
def test_llm_package_has_no_external_provider_or_forbidden_imports() -> None:
    forbidden_roots = {"openai", "anthropic", "google", "litellm", "langchain", "ollama"}
    for py_file in sorted(LLM_DIR.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".", 1)[0] not in forbidden_roots
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".", 1)[0] not in forbidden_roots


@pytest.mark.integration
@pytest.mark.ollama
def test_live_local_ollama_readiness_and_structured_inference(
    approved_privacy_decision: PrivacyDecisionReference,
) -> None:
    settings = LLMSettings()
    provider = OllamaProvider(settings)
    readiness = provider.check_readiness(force_refresh=True)
    assert readiness.runtime_status == RuntimeStatus.AVAILABLE, readiness.error
    assert readiness.is_ready is True, f"Model '{settings.model_name}' not ready: {readiness.error}"

    req = InferenceRequest(
        request_id="req_live_ollama_001",
        run_id="run_live_ollama_001",
        correlation_id="corr_live_ollama_001",
        requester="T2.verifier",
        messages=(
            LLMMessage(
                role=MessageRole.SYSTEM,
                content="Respond ONLY with JSON matching the requested schema.",
            ),
            LLMMessage(
                role=MessageRole.USER,
                content=(
                    "Suggest one scikit-learn classifier name and integer max_depth "
                    "for tabular data."
                ),
            ),
        ),
        response_format=StructuredOutputSpec(
            mode=ResponseFormatMode.JSON_SCHEMA,
            schema_name="t2.smoke_candidate",
            schema_version="1.0",
            json_schema={
                "type": "object",
                "required": ["estimator", "max_depth"],
                "additionalProperties": False,
                "properties": {
                    "estimator": {"type": "string"},
                    "max_depth": {"type": "integer"},
                },
            },
            allow_json_mode_fallback=True,
        ),
        contains_dataset_context=True,
        privacy_decision=approved_privacy_decision,
    )
    resp = provider.infer(req)
    assert resp.status == InferenceStatus.SUCCEEDED, resp.error
    assert resp.parsed_json is not None
    assert isinstance(resp.parsed_json["estimator"], str)
    assert isinstance(resp.parsed_json["max_depth"], int)
