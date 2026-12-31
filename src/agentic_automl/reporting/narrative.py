"""M5.4 — Optional D4-sanitized, evidence-grounded LLM narrative generator."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from agentic_automl.contracts import (
    PrivacyDecisionReference,
    PrivacyDecisionStatus,
)
from agentic_automl.llm import (
    InferenceRequest,
    InferenceStatus,
    LLMMessage,
    LLMProvider,
    MessageRole,
    ResponseFormatMode,
    StructuredOutputSpec,
)
from agentic_automl.reporting.schemas import ExperimentReport, GroundedNarrative

_SENSITIVE_LEAK_PATTERNS = (
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"(?<![.\d-])\d{3}-\d{2}-\d{4}(?![.\d-])"),
    re.compile(r"-----BEGIN\s+(?:[A-Z ]+\s+)?PRIVATE KEY-----"),
)

_NARRATIVE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "executive_summary_narrative": {"type": "string"},
        "key_findings": {"type": "array", "items": {"type": "string"}},
        "caveats_summary": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["executive_summary_narrative", "key_findings", "caveats_summary"],
}


class GroundedNarrativeGenerator:
    """Generates optional summary prose strictly from sanitized ExperimentReport facts."""

    def __init__(self, provider: LLMProvider | None = None) -> None:
        self._provider = provider

    def _build_sanitized_summary_payload(self, report: ExperimentReport) -> dict[str, Any]:
        selected = (
            report.comparison_and_selection.get("selected_candidate_id")
            if report.comparison_and_selection
            else None
        )
        sel_est = (
            report.comparison_and_selection.get("selected_estimator_id")
            if report.comparison_and_selection
            else None
        )
        primary_metric = report.executive_summary.get("primary_metric")
        val_best: float | None = None
        if report.comparison_and_selection:
            table = report.comparison_and_selection.get("comparison_table") or []
            if table:
                val_best = table[0].get("primary_score")

        ft_score = (
            report.final_model_performance.get("primary_score")
            if report.final_test_evaluated and report.final_model_performance
            else None
        )
        return {
            "run_id": report.run_id,
            "report_status": report.report_status.value,
            "task_type": (
                report.dataset_and_task.get("task_type") if report.dataset_and_task else None
            ),
            "selected_candidate_id": selected,
            "selected_estimator_id": sel_est,
            "primary_metric": primary_metric,
            "validation_primary_score": val_best,
            "final_test_evaluated": report.final_test_evaluated,
            "final_test_primary_score": ft_score,
            "warnings_count": len(report.limitations_and_warnings.get("warnings", [])),
            "incomplete_count": len(
                report.limitations_and_warnings.get("incomplete_or_failed_work", [])
            ),
        }

    def generate(
        self,
        report: ExperimentReport,
        *,
        privacy_decision: PrivacyDecisionReference | None,
    ) -> GroundedNarrative:
        if self._provider is None:
            return GroundedNarrative(
                enabled=False,
                grounded=False,
                warnings=("No F2 LLM provider configured for optional narrative generation.",),
            )
        if privacy_decision is None or privacy_decision.status not in {
            PrivacyDecisionStatus.APPROVED,
            PrivacyDecisionStatus.REDACTED_APPROVED,
        }:
            return GroundedNarrative(
                enabled=True,
                grounded=False,
                warnings=(
                    "Optional narrative skipped: valid D4 privacy approval is required.",
                ),
            )

        sanitized = self._build_sanitized_summary_payload(report)
        payload_text = json.dumps(sanitized, sort_keys=True)
        for pat in _SENSITIVE_LEAK_PATTERNS:
            if pat.search(payload_text):
                return GroundedNarrative(
                    enabled=True,
                    grounded=False,
                    warnings=("Narrative prompt rejected by M5 privacy check.",),
                )

        req = InferenceRequest(
            request_id=f"req_{uuid.uuid4().hex[:12]}",
            run_id=report.run_id,
            correlation_id=report.correlation_id,
            requester="M5.GroundedNarrativeGenerator",
            messages=(
                LLMMessage(
                    role=MessageRole.SYSTEM,
                    content=(
                        "Summarize ONLY the provided sanitized AutoML experiment facts in plain "
                        "English. Do not invent metrics, change selection, or claim final-test "
                        "results when final_test_evaluated is false."
                    ),
                ),
                LLMMessage(
                    role=MessageRole.USER,
                    content=f"Sanitized validated report summary:\n{payload_text}",
                ),
            ),
            response_format=StructuredOutputSpec(
                mode=ResponseFormatMode.JSON_SCHEMA,
                schema_name="m5.grounded_narrative",
                schema_version="1.0",
                json_schema=_NARRATIVE_JSON_SCHEMA,
                allow_json_mode_fallback=True,
            ),
            contains_dataset_context=True,
            privacy_decision=privacy_decision,
        )
        resp = self._provider.infer(req)
        if resp.status != InferenceStatus.SUCCEEDED or resp.parsed_json is None:
            return GroundedNarrative(
                enabled=True,
                grounded=False,
                provider_model=resp.model_name,
                privacy_decision_id=privacy_decision.decision_id,
                warnings=(
                    "Optional narrative generation failed; authoritative report unaffected.",
                ),
            )

        text = str(resp.parsed_json.get("executive_summary_narrative", "")).strip()
        findings = tuple(str(x) for x in resp.parsed_json.get("key_findings", ()))
        caveats = tuple(str(x) for x in resp.parsed_json.get("caveats_summary", ()))

        # Grounding verification: reject narrative if it hallucinates final-test pass when unrun,
        # or cites another candidate ID as selected.
        selected_id = sanitized["selected_candidate_id"]
        ungrounded_reasons: list[str] = []
        if not text:
            ungrounded_reasons.append("Empty narrative text")
        if selected_id and selected_id not in text:
            ungrounded_reasons.append("Narrative omitted selected_candidate_id")
        if not report.final_test_evaluated and "final test passed" in text.lower():
            ungrounded_reasons.append(
                "Narrative claimed final test passed when not evaluated"
            )

        if ungrounded_reasons:
            return GroundedNarrative(
                enabled=True,
                grounded=False,
                provider_model=resp.model_name,
                privacy_decision_id=privacy_decision.decision_id,
                warnings=tuple(
                    f"Narrative rejected as ungrounded ({r}); authoritative report preserved."
                    for r in ungrounded_reasons
                ),
            )

        return GroundedNarrative(
            enabled=True,
            grounded=True,
            executive_summary_narrative=text,
            key_findings=findings,
            caveats_summary=caveats,
            provider_model=resp.model_name,
            privacy_decision_id=privacy_decision.decision_id,
        )
