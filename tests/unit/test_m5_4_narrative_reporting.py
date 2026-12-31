"""Tests for M5.4 — Optional Grounded Narrative & Privacy Bounds (XIV-113)."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from agentic_automl.contracts import (
    DatasetReference,
    PrivacyDecisionReference,
    PrivacyDecisionStatus,
)
from agentic_automl.evaluation import ModelSelector, SelectionPolicy
from agentic_automl.llm import (
    LLMSettings,
    ModelAvailability,
    ReadinessReport,
    ResponseFormatMode,
    RuntimeStatus,
)
from agentic_automl.llm.provider import LLMProvider, ProviderCallOutput
from agentic_automl.llm.schemas import EffectiveGenerationConfig, InferenceRequest
from agentic_automl.pipelines import PipelineTaskType
from agentic_automl.reporting import ReportController
from agentic_automl.training import (
    MetricDirection,
    MetricIdentity,
    MetricScoreSet,
    PartitionLabel,
    SplitStrategyKind,
    TrainingJobStatus,
    TrainingResult,
)


class _FakeNarrativeProvider(LLMProvider):
    def __init__(self, payload: dict[str, object]) -> None:
        super().__init__(LLMSettings())
        self._payload = payload
        self.captured_requests: list[InferenceRequest] = []

    def _probe_runtime_and_model(self, timeout_seconds: float) -> ReadinessReport:
        return ReadinessReport(
            provider="ollama",
            endpoint=self.settings.endpoint,
            configured_model=self.settings.model_name,
            runtime_status=RuntimeStatus.AVAILABLE,
            model_availability=ModelAvailability.AVAILABLE,
            runtime_version="0.40",
            model_digest="sha256:fake",
            available_models=(self.settings.model_name,),
        )

    def _execute_provider_call(
        self,
        *,
        request: InferenceRequest,
        effective_generation: EffectiveGenerationConfig,
        response_mode: ResponseFormatMode,
        timeout_seconds: float,
    ) -> ProviderCallOutput:
        self.captured_requests.append(request)
        return ProviderCallOutput(
            text_content=json.dumps(self._payload),
            done=True,
            done_reason="stop",
            model_name="qwen2.5:3b",
            model_digest="sha256:fake",
            runtime_version="0.40",
            prompt_tokens=50,
            completion_tokens=40,
            response_mode_used=response_mode,
        )


def _setup_report_inputs():
    ds = DatasetReference(
        dataset_id="ds_m5_4",
        dataset_version="v1",
        fingerprint_sha256="a" * 64,
        row_count=50,
        column_count=4,
    )
    tr = TrainingResult(
        run_id="run_m5_4",
        experiment_id="exp_m5_4",
        candidate_id="cand_winner",
        correlation_id="corr_m5_4",
        status=TrainingJobStatus.SUCCEEDED,
        dataset_reference=ds,
        target_column="y",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        pipeline_spec_version="1.0",
        registry_version="p1-1.0",
        pipeline_config_hash="c" * 64,
        estimator_id="clf_random_forest",
        metric_identity=MetricIdentity(
            metric_name="f1",
            direction=MetricDirection.MAXIMIZE,
            averaging="binary",
            task_type=PipelineTaskType.BINARY_CLASSIFICATION,
            validation_protocol=SplitStrategyKind.STRATIFIED_KFOLD,
            split_id="b" * 64,
            dataset_version="v1",
            pipeline_config_hash="c" * 64,
            partition_label=PartitionLabel.VALIDATION,
        ),
        validation_metrics=MetricScoreSet(
            primary_metric_name="f1", primary_score=0.87, metrics={"f1": 0.87}
        ),
        random_seed=42,
        duration_seconds=0.4,
    )
    sel = ModelSelector().compare_and_select(
        run_id="run_m5_4",
        correlation_id="corr_m5_4",
        dataset_reference=ds,
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        policy=SelectionPolicy(primary_metric="f1", direction=MetricDirection.MAXIMIZE),
        training_results=[tr],
    )
    priv = PrivacyDecisionReference(
        decision_id="priv_m5_4",
        status=PrivacyDecisionStatus.REDACTED_APPROVED,
        policy_version="d4-1.0",
        dataset_version="v1",
        decided_at=datetime(2026, 12, 31, 8, 0, 0, tzinfo=UTC),
        sanitized_context_ref="sanitized/m5_4.json",
    )
    return tr, sel, priv


def test_grounded_narrative_succeeds_and_ungrounded_narrative_is_rejected() -> None:
    tr, sel, priv = _setup_report_inputs()

    good_provider = _FakeNarrativeProvider(
        {
            "executive_summary_narrative": (
                "Candidate cand_winner achieved validation f1=0.8700. Final test was not run."
            ),
            "key_findings": ["cand_winner selected via primary metric f1."],
            "caveats_summary": ["Final test partition remains unevaluated."],
        }
    )
    out = ReportController(llm_provider=good_provider).generate_report(
        run_id="run_m5_4",
        correlation_id="corr_m5_4",
        privacy_decision=priv,
        training_results=[tr],
        selection_record=sel,
        enable_narrative=True,
    )
    assert out.report.narrative is not None
    assert out.report.narrative.grounded is True
    assert "cand_winner" in out.html_content
    assert len(good_provider.captured_requests) == 1
    assert good_provider.captured_requests[0].privacy_decision == priv

    # Ungrounded narrative (hallucinates final test passed & wrong candidate) is rejected safely.
    bad_provider = _FakeNarrativeProvider(
        {
            "executive_summary_narrative": "Final test passed with candidate_other!",
            "key_findings": ["Other model won."],
            "caveats_summary": [],
        }
    )
    out_bad = ReportController(llm_provider=bad_provider).generate_report(
        run_id="run_m5_4",
        correlation_id="corr_m5_4",
        privacy_decision=priv,
        training_results=[tr],
        selection_record=sel,
        enable_narrative=True,
    )
    assert out_bad.report.narrative is not None
    assert out_bad.report.narrative.grounded is False
    # Authoritative M3 selection & M1 metrics remain untouched!
    assert out_bad.report.comparison_and_selection["selected_candidate_id"] == "cand_winner"
    assert out_bad.report.final_test_evaluated is False
