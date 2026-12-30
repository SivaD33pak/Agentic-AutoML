"""Tests for D4.4 — Local-only MVP policy, no hidden external fallback, and F2 gate (XIV-42)."""

from __future__ import annotations

import json
import urllib.error
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import DatasetManager, DatasetProfiler
from agentic_automl.llm import (
    HttpResponse,
    InferenceStatus,
    LLMErrorCode,
    LLMSettings,
    OllamaProvider,
    ResponseFormatMode,
    StructuredOutputSpec,
)
from agentic_automl.privacy import (
    D4F2InferenceGate,
    DestinationKind,
    PrivacyController,
    PrivacyError,
    PrivacyErrorCode,
    evaluate_destination_policy,
)


class _MockTransport:
    def __init__(self, *, fail_chat: bool = False) -> None:
        self.fail_chat = fail_chat
        self.called_urls: list[str] = []

    def request(
        self,
        method: str,
        url: str,
        *,
        payload: Mapping[str, Any] | None = None,
        timeout_seconds: float,
    ) -> HttpResponse:
        self.called_urls.append(url)
        if url.endswith("/api/tags"):
            return HttpResponse(200, json.dumps({"models": [{"name": "qwen2.5:3b"}]}))
        if url.endswith("/api/version"):
            return HttpResponse(200, json.dumps({"version": "0.40.21"}))
        if self.fail_chat:
            raise urllib.error.URLError("local ollama offline")
        return HttpResponse(
            200,
            json.dumps(
                {
                    "done": True,
                    "prompt_eval_count": 30,
                    "eval_count": 12,
                    "message": {"content": '{"plan":"safe_local_plan"}'},
                }
            ),
        )


@pytest.mark.unit
def test_external_destinations_blocked_and_local_failure_has_no_fallback(
    isolated_workspace: ManagedWorkspace,
    synthetic_pii_csv: Path,
) -> None:
    ext = evaluate_destination_policy(DestinationKind.EXTERNAL_LLM, "https://api.example.com/v1")
    assert ext.allowed is False
    assert ext.external_fallback_permitted is False

    non_loopback = evaluate_destination_policy(
        DestinationKind.LOCAL_LLM, "http://192.168.1.50:11434"
    )
    assert non_loopback.allowed is False

    manager = DatasetManager(isolated_workspace)
    ver = manager.ingest_local_path(synthetic_pii_csv).version_record
    assert ver is not None
    prof = DatasetProfiler().profile_dataset(
        manager, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="approved"
    )
    controller = PrivacyController(isolated_workspace, manager)

    blocked_assessment = controller.assess_and_sanitize(
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        profile=prof,
        destination_kind=DestinationKind.EXTERNAL_LLM,
        endpoint="https://api.example.com/v1",
    )
    assert blocked_assessment.llm_context_release_authorized is False
    # Local ML path remains independently authorized even when external LLM is blocked.
    assert blocked_assessment.local_ml_authorized is True

    # Approved local assessment dispatches via F2 privacy gate cleanly.
    ok_assessment = controller.assess_and_sanitize(
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        profile=prof,
        destination_kind=DestinationKind.LOCAL_LLM,
        endpoint="http://127.0.0.1:11434",
    )
    assert ok_assessment.llm_context_release_authorized is True

    gate_ok = D4F2InferenceGate(
        OllamaProvider(LLMSettings(), transport=_MockTransport()), controller
    )
    resp = gate_ok.infer_with_sanitized_context(
        request_id="req_d4f2_1",
        run_id="run_d4f2_1",
        correlation_id="corr_d4f2_1",
        requester="A2.planner",
        profile=prof,
        assessment=ok_assessment,
        system_prompt="Return a concise JSON plan.",
        user_instruction="Plan tabular classification.",
        response_format=StructuredOutputSpec(
            mode=ResponseFormatMode.JSON_OBJECT,
            schema_name="a2.plan",
            schema_version="1.0",
        ),
    )
    assert resp.status == InferenceStatus.SUCCEEDED
    assert resp.parsed_json is not None

    # Local runtime failure returns failure directly with zero external fallback.
    down_transport = _MockTransport(fail_chat=True)
    gate_down = D4F2InferenceGate(
        OllamaProvider(LLMSettings(max_retries=0), transport=down_transport), controller
    )
    fail_resp = gate_down.infer_with_sanitized_context(
        request_id="req_d4f2_2",
        run_id="run_d4f2_1",
        correlation_id="corr_d4f2_1",
        requester="A2.planner",
        profile=prof,
        assessment=ok_assessment,
        system_prompt="Return a concise JSON plan.",
        user_instruction="Plan tabular classification.",
        response_format=StructuredOutputSpec(
            mode=ResponseFormatMode.JSON_OBJECT,
            schema_name="a2.plan",
            schema_version="1.0",
        ),
    )
    assert fail_resp.status == InferenceStatus.FAILED
    assert fail_resp.error is not None
    assert fail_resp.error.code == LLMErrorCode.CONNECTION_FAILED.value
    assert all("127.0.0.1" in u for u in down_transport.called_urls)

    # Blocked assessment cannot dispatch through gate.
    with pytest.raises(PrivacyError) as exc_gate:
        gate_ok.infer_with_sanitized_context(
            request_id="req_d4f2_3",
            run_id="run_d4f2_1",
            correlation_id="corr_d4f2_1",
            requester="A2.planner",
            profile=prof,
            assessment=blocked_assessment,
            system_prompt="Plan",
            user_instruction="Plan",
            response_format=StructuredOutputSpec(
                mode=ResponseFormatMode.JSON_OBJECT,
                schema_name="a2.plan",
                schema_version="1.0",
            ),
        )
    assert exc_gate.value.error_info.code == PrivacyErrorCode.VALIDATION_FAILED.value
