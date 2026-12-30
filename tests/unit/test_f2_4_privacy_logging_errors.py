"""Tests for F2.4 — D4 privacy gate, safe operational logging, and error normalization (XIV-13)."""

from __future__ import annotations

import io
import json
import logging
import urllib.error
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from agentic_automl.config import AppSettings, LogFormat, configure_logging
from agentic_automl.contracts import (
    ErrorCategory,
    PrivacyDecisionReference,
    PrivacyDecisionStatus,
)
from agentic_automl.llm import (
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


class _SpyTransport:
    def __init__(self, chat_response: HttpResponse | Exception | None = None) -> None:
        self.chat_called = False
        self._chat_response = chat_response or HttpResponse(
            200,
            json.dumps(
                {
                    "done": True,
                    "prompt_eval_count": 15,
                    "eval_count": 7,
                    "message": {"content": '{"summary":"safe_result"}'},
                }
            ),
        )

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
        self.chat_called = True
        if isinstance(self._chat_response, Exception):
            raise self._chat_response
        return self._chat_response


def _dataset_request(
    *,
    decision: PrivacyDecisionReference | None,
    prompt_marker: str = "SANITIZED_FEATURE_PROFILE_ONLY",
) -> InferenceRequest:
    return InferenceRequest(
        request_id="req_priv_001",
        run_id="run_priv_001",
        correlation_id="corr_priv_001",
        task_id="task_plan",
        requester="A2.planner",
        messages=(LLMMessage(role=MessageRole.USER, content=prompt_marker),),
        response_format=StructuredOutputSpec(
            mode=ResponseFormatMode.JSON_OBJECT,
            schema_name="a2.plan_summary",
            schema_version="1.0",
        ),
        contains_dataset_context=True,
        privacy_decision=decision,
    )


@pytest.mark.unit
def test_privacy_gate_blocks_unapproved_dataset_context_before_provider() -> None:
    blocked_decisions: list[PrivacyDecisionReference | None] = [
        None,
        PrivacyDecisionReference(
            decision_id="priv_pending",
            status=PrivacyDecisionStatus.PENDING,
        ),
        PrivacyDecisionReference(
            decision_id="priv_denied",
            status=PrivacyDecisionStatus.DENIED,
        ),
    ]

    for decision in blocked_decisions:
        transport = _SpyTransport()
        provider = OllamaProvider(LLMSettings(), transport=transport)
        resp = provider.infer(_dataset_request(decision=decision))
        assert resp.status == InferenceStatus.FAILED
        assert resp.attempts == 0
        assert transport.chat_called is False
        assert resp.error is not None
        assert resp.error.code == LLMErrorCode.PRIVACY_GATE_REJECTED.value
        assert resp.error.category == ErrorCategory.PRIVACY
        assert resp.error.retryable is False

    for ok_status in (
        PrivacyDecisionStatus.APPROVED,
        PrivacyDecisionStatus.REDACTED_APPROVED,
    ):
        transport = _SpyTransport()
        provider = OllamaProvider(LLMSettings(), transport=transport)
        ok_decision = PrivacyDecisionReference(
            decision_id="priv_ok",
            status=ok_status,
            policy_version="d4-1.0",
            dataset_version="v1",
            sanitized_context_ref="sanitized/ds_v1.json",
        )
        resp = provider.infer(_dataset_request(decision=ok_decision))
        assert resp.status == InferenceStatus.SUCCEEDED
        assert transport.chat_called is True


@pytest.mark.unit
def test_operational_logs_never_leak_prompts_or_raw_outputs(tmp_path: Path) -> None:
    secret_prompt = "PRIVATE_SYNTHETIC_PROMPT_MARKER_DO_NOT_LOG"
    transport = _SpyTransport(
        HttpResponse(
            200,
            json.dumps(
                {
                    "done": True,
                    "prompt_eval_count": 20,
                    "eval_count": 10,
                    "message": {"content": '{"secret_output":"RAW_OUTPUT_DO_NOT_LOG"}'},
                }
            ),
        )
    )
    log_stream = io.StringIO()
    settings = AppSettings(
        environment="testing",
        workspace_root=tmp_path / "ws",
        log_format=LogFormat.JSON,
        log_level="INFO",
    )
    configure_logging(settings, stream=log_stream)
    logging.getLogger("agentic_automl.llm").setLevel(logging.INFO)

    provider = OllamaProvider(LLMSettings(), transport=transport)
    resp = provider.infer(
        _dataset_request(
            decision=PrivacyDecisionReference(
                decision_id="priv_01",
                status=PrivacyDecisionStatus.REDACTED_APPROVED,
            ),
            prompt_marker=secret_prompt,
        )
    )

    assert resp.status == InferenceStatus.SUCCEEDED
    raw_lines = [line for line in log_stream.getvalue().splitlines() if line.strip()]
    assert raw_lines
    parsed = json.loads(raw_lines[-1])
    assert parsed["run_id"] == "run_priv_001"
    assert parsed["correlation_id"] == "corr_priv_001"
    assert "req_priv_001" in parsed["message"]
    assert "llm_inference" in parsed["message"]
    assert secret_prompt not in log_stream.getvalue()
    assert "RAW_OUTPUT_DO_NOT_LOG" not in log_stream.getvalue()


@pytest.mark.unit
def test_error_normalization_covers_empty_connection_and_unsupported_format() -> None:
    empty_provider = OllamaProvider(
        LLMSettings(max_retries=0),
        transport=_SpyTransport(
            HttpResponse(200, json.dumps({"done": True, "message": {"content": "   "}}))
        ),
    )
    empty_resp = empty_provider.infer(_dataset_request(decision=None).model_copy(
        update={"contains_dataset_context": False}
    ))
    assert empty_resp.status == InferenceStatus.FAILED
    assert empty_resp.error is not None
    assert empty_resp.error.code == LLMErrorCode.EMPTY_RESPONSE.value

    conn_provider = OllamaProvider(
        LLMSettings(max_retries=0),
        transport=_SpyTransport(urllib.error.URLError("connection reset")),
    )
    conn_resp = conn_provider.infer(
        _dataset_request(decision=None).model_copy(update={"contains_dataset_context": False})
    )
    assert conn_resp.status == InferenceStatus.FAILED
    assert conn_resp.error is not None
    assert conn_resp.error.code == LLMErrorCode.CONNECTION_FAILED.value
    assert conn_resp.error.retryable is True

    fmt_provider = OllamaProvider(
        LLMSettings(max_retries=0),
        transport=_SpyTransport(HttpResponse(400, '{"error":"invalid format"}')),
    )
    fmt_resp = fmt_provider.infer(
        _dataset_request(decision=None).model_copy(update={"contains_dataset_context": False})
    )
    assert fmt_resp.status == InferenceStatus.FAILED
    assert fmt_resp.error is not None
    assert fmt_resp.error.code == LLMErrorCode.UNSUPPORTED_RESPONSE_FORMAT.value
