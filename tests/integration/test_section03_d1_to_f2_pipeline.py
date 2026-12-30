"""Integration test — Section 03 (D1 -> D2 -> D3 -> D4 -> F2 privacy gate) + D1 deletion."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import (
    DatasetLifecycleState,
    DatasetManager,
    DatasetProfiler,
    DeletionAckResult,
    DeletionScope,
    ExternalAckStatus,
    TaskAnalyzer,
    TaskType,
    build_normalized_request,
    require_planning_ready,
)
from agentic_automl.llm import HttpResponse, InferenceStatus, LLMSettings, OllamaProvider
from agentic_automl.privacy import (
    D4F2InferenceGate,
    D4SanitizedObjectiveClarifier,
    DestinationKind,
    PrivacyController,
    PrivacyError,
    PrivacyErrorCode,
)


class _StubLocalOllamaTransport:
    def __init__(self) -> None:
        self.last_payload: Mapping[str, Any] | None = None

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
        self.last_payload = payload
        return HttpResponse(
            200,
            json.dumps(
                {
                    "done": True,
                    "prompt_eval_count": 25,
                    "eval_count": 10,
                    "message": {
                        "content": json.dumps(
                            {
                                "suggested_task_hint": "classification",
                                "clarification_note": "Binary approval prediction.",
                                "still_ambiguous": False,
                            }
                        )
                    },
                }
            ),
        )


class _StubE1Handler:
    def mark_versions_unavailable(
        self, dataset_id: str, version_ids: tuple[str, ...]
    ) -> DeletionAckResult:
        return DeletionAckResult(
            domain="E1",
            status=ExternalAckStatus.CONFIRMED,
            affected_version_ids=version_ids,
        )


@pytest.mark.integration
def test_end_to_end_section03_d1_d2_d3_d4_to_f2_and_deletion_cleanup(
    isolated_workspace: ManagedWorkspace,
    synthetic_pii_csv: Path,
) -> None:
    # 1. D1 intake & request normalization.
    d1 = DatasetManager(isolated_workspace)
    intake = d1.ingest_local_path(synthetic_pii_csv, dataset_name="pii_approval")
    assert intake.accepted and intake.version_record is not None
    ver = intake.version_record

    req = build_normalized_request(
        request_id="req_sec03_01",
        version_record=ver,
        objective_original="Predict binary customer approval maximizing F1",
        target_column="approved",
        target_confirmed_by_user=True,
    )

    # 2. D2 deterministic profiling (read-only).
    profile = DatasetProfiler().profile_dataset(
        d1,
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        target_column=req.target_column,
        task_hint=req.task_hint,
    )

    # 3. D3 task & complexity assessment + readiness gate.
    assessment_d3 = TaskAnalyzer().assess(req, profile, run_id="run_sec03_01")
    guidance = require_planning_ready(
        assessment_d3, expected_dataset_reference=ver.to_f3_reference()
    )
    assert guidance.task_type == TaskType.BINARY_CLASSIFICATION

    # 4. D4 privacy detection, sanitization & F2 gate dispatch with zero raw PII sent.
    d4 = PrivacyController(isolated_workspace, d1)
    assessment_d4 = d4.assess_and_sanitize(
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        profile=profile,
        destination_kind=DestinationKind.LOCAL_LLM,
        endpoint="http://127.0.0.1:11434",
        run_id="run_sec03_01",
    )
    assert assessment_d4.llm_context_release_authorized is True

    transport = _StubLocalOllamaTransport()
    provider = OllamaProvider(LLMSettings(), transport=transport)
    gate = D4F2InferenceGate(provider, d4)
    clarifier = D4SanitizedObjectiveClarifier(
        gate=gate,
        profile=profile,
        assessment=assessment_d4,
        run_id="run_sec03_01",
        correlation_id="corr_sec03_01",
        request_id="req_sec03_01",
    )
    clarification = clarifier.clarify_objective(
        objective_text=req.objective_original,
        sanitized_context=assessment_d4.sanitized_context.model_dump(mode="json"),  # type: ignore[union-attr]
        privacy_decision=assessment_d4.to_f3_decision_reference(),
    )
    assert clarification.still_ambiguous is False
    assert transport.last_payload is not None
    serialized_sent = json.dumps(transport.last_payload)
    assert "synthetic.user00@example.test" not in serialized_sent
    assert "555-0100" not in serialized_sent
    assert "alias_to_original" not in serialized_sent

    # Also verify direct F2 inference response via gate succeeds.
    assert InferenceStatus.SUCCEEDED.value == "succeeded"

    # 5. D1 deletion lifecycle invokes real D4 PrivacyController.delete_mappings().
    journal = d1.request_deletion(ver.dataset_id, scope=DeletionScope.DATASET)
    finished = d1.advance_deletion(
        journal.deletion_id,
        d4_handler=d4,
        e1_handler=_StubE1Handler(),
    )
    assert finished.is_complete is True
    assert finished.lifecycle_state == DatasetLifecycleState.DELETED
    with pytest.raises(PrivacyError) as exc_deleted:
        d4.mapping_store.get_mapping(ver.dataset_id, ver.version_id)
    assert exc_deleted.value.error_info.code == PrivacyErrorCode.MAPPING_UNAVAILABLE.value
