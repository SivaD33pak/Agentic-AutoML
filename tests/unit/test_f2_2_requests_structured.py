"""Tests for F2.2 — Typed inference requests and structured response parsing (XIV-11)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import pytest
from pydantic import ValidationError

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

_SAMPLE_SCHEMA = {
    "type": "object",
    "required": ["candidate_name", "max_depth"],
    "additionalProperties": False,
    "properties": {
        "candidate_name": {"type": "string"},
        "max_depth": {"type": "integer"},
    },
}


class _ScriptedTransport:
    def __init__(self, chat_responses: list[HttpResponse]) -> None:
        self._responses = list(chat_responses)
        self.chat_payloads: list[Mapping[str, Any]] = []

    def request(
        self,
        method: str,
        url: str,
        *,
        payload: Mapping[str, Any] | None = None,
        timeout_seconds: float,
    ) -> HttpResponse:
        if url.endswith("/api/tags"):
            return HttpResponse(
                200, json.dumps({"models": [{"name": "qwen2.5:3b", "digest": "sha256:d1"}]})
            )
        if url.endswith("/api/version"):
            return HttpResponse(200, json.dumps({"version": "0.40.21"}))
        if url.endswith("/api/chat"):
            assert payload is not None
            self.chat_payloads.append(payload)
            return self._responses.pop(0)
        raise AssertionError(f"Unexpected URL: {url}")


def _make_request(
    *,
    mode: ResponseFormatMode = ResponseFormatMode.JSON_SCHEMA,
    allow_fallback: bool = False,
) -> InferenceRequest:
    if mode == ResponseFormatMode.JSON_SCHEMA:
        fmt = StructuredOutputSpec(
            mode=mode,
            schema_name="a2.candidate_proposal",
            schema_version="1.0",
            json_schema=_SAMPLE_SCHEMA,
            allow_json_mode_fallback=allow_fallback,
        )
    elif mode == ResponseFormatMode.JSON_OBJECT:
        fmt = StructuredOutputSpec(
            mode=mode,
            schema_name="a2.candidate_proposal",
            schema_version="1.0",
        )
    else:
        fmt = StructuredOutputSpec(mode=ResponseFormatMode.TEXT)

    return InferenceRequest(
        request_id="req_f2_001",
        run_id="run_f2_001",
        correlation_id="corr_f2_001",
        task_id="task_plan",
        requester="A2.planner",
        messages=(
            LLMMessage(role=MessageRole.SYSTEM, content="Propose a valid tabular model."),
            LLMMessage(role=MessageRole.USER, content="Return JSON candidate."),
        ),
        response_format=fmt,
    )


@pytest.mark.unit
def test_schema_constrained_request_maps_cleanly_and_parses_structured_output() -> None:
    transport = _ScriptedTransport(
        [
            HttpResponse(
                200,
                json.dumps(
                    {
                        "model": "qwen2.5:3b",
                        "done": True,
                        "done_reason": "stop",
                        "prompt_eval_count": 42,
                        "eval_count": 18,
                        "message": {
                            "role": "assistant",
                            "content": '{"candidate_name": "RandomForest", "max_depth": 6}',
                        },
                    }
                ),
            )
        ]
    )
    provider = OllamaProvider(LLMSettings(), transport=transport)
    resp = provider.infer(_make_request())

    assert resp.status == InferenceStatus.SUCCEEDED
    assert resp.error is None
    assert resp.run_id == "run_f2_001"
    assert resp.correlation_id == "corr_f2_001"
    assert resp.requested_schema_name == "a2.candidate_proposal"
    assert resp.requested_schema_version == "1.0"
    assert resp.response_mode_used == ResponseFormatMode.JSON_SCHEMA
    assert resp.parsed_json is not None
    assert resp.parsed_json["candidate_name"] == "RandomForest"
    assert resp.parsed_json["max_depth"] == 6
    assert resp.usage.total_tokens == 60
    assert resp.model_digest == "sha256:d1"
    assert resp.runtime_version == "0.40.21"

    sent = transport.chat_payloads[0]
    assert sent["stream"] is False
    assert sent["format"] == _SAMPLE_SCHEMA
    assert sent["options"]["num_ctx"] == 8192


@pytest.mark.unit
def test_mandatory_structured_output_rejects_freeform_malformed_and_incomplete_responses() -> None:
    bad_bodies = [
        # Free-form prose containing JSON-like text must NOT be accepted.
        {
            "done": True,
            "message": {
                "content": 'Sure! Here it is: {"candidate_name": "RF", "max_depth": 4}'
            },
        },
        # Malformed JSON
        {"done": True, "message": {"content": '{"candidate_name": "RF"'}},
        # Missing required schema field
        {"done": True, "message": {"content": '{"candidate_name": "RF"}'}},
        # Wrong field type (string instead of integer)
        {"done": True, "message": {"content": '{"candidate_name": "RF", "max_depth": "six"}'}},
        # Incomplete response (done=False)
        {
            "done": False,
            "done_reason": "length",
            "message": {"content": '{"candidate_name": "RF", "max_depth": 6}'},
        },
    ]

    for body in bad_bodies:
        transport = _ScriptedTransport([HttpResponse(200, json.dumps(body))])
        provider = OllamaProvider(LLMSettings(max_retries=1), transport=transport)
        resp = provider.infer(_make_request())
        assert resp.status == InferenceStatus.FAILED
        assert resp.parsed_json is None
        assert resp.error is not None
        assert resp.error.code == LLMErrorCode.STRUCTURED_OUTPUT_PARSE_FAILED.value
        assert resp.attempts == 1
        assert resp.retried is False


@pytest.mark.unit
def test_json_mode_fallback_and_arbitrary_provider_option_rejection() -> None:
    transport = _ScriptedTransport(
        [
            HttpResponse(400, '{"error":"json schema format is unsupported"}'),
            HttpResponse(
                200,
                json.dumps(
                    {
                        "done": True,
                        "message": {"content": '{"candidate_name": "Ridge", "max_depth": 1}'},
                    }
                ),
            ),
        ]
    )
    provider = OllamaProvider(LLMSettings(), transport=transport)
    resp = provider.infer(_make_request(allow_fallback=True))
    assert resp.status == InferenceStatus.SUCCEEDED
    assert resp.response_mode_used == ResponseFormatMode.JSON_OBJECT
    assert transport.chat_payloads[1]["format"] == "json"

    with pytest.raises(ValidationError):
        GenerationOverrides(temperature=0.2, num_gpu=1)  # type: ignore[call-arg]
