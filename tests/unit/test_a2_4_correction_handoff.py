"""Tests for A2.4 — Bounded Plan Correction & A3 Handoff (XIV-55)."""

from __future__ import annotations

import json

import pytest

from agentic_automl.agents import (
    AgentError,
    AgentErrorCode,
    AgentSettings,
    ExperimentPlanner,
    PlanGenerationRequest,
    PlanningContext,
)
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.llm import (
    LLMProvider,
    LLMSettings,
    ModelAvailability,
    ReadinessReport,
    ResponseFormatMode,
    RuntimeStatus,
)
from agentic_automl.llm.provider import ProviderCallOutput
from agentic_automl.privacy import PrivacyController


class _SeqLLMProvider(LLMProvider):
    def __init__(self, payloads: list[dict]) -> None:
        super().__init__(LLMSettings())
        self._payloads = list(payloads)

    def _probe_runtime_and_model(self, timeout_seconds: float) -> ReadinessReport:
        return ReadinessReport(
            provider="ollama",
            endpoint=self._settings.endpoint,
            configured_model=self._settings.model_name,
            runtime_status=RuntimeStatus.AVAILABLE,
            model_availability=ModelAvailability.AVAILABLE,
        )

    def _execute_provider_call(
        self,
        *,
        request,
        effective_generation,
        response_mode: ResponseFormatMode,
        timeout_seconds: float,
    ) -> ProviderCallOutput:
        payload = self._payloads.pop(0)
        return ProviderCallOutput(
            text_content=json.dumps(payload),
            done=True,
            done_reason="stop",
            model_name=self._settings.model_name,
            model_digest="sha256:fake",
            runtime_version="0.40",
            prompt_tokens=100,
            completion_tokens=60,
            response_mode_used=response_mode,
        )


def _setup_ctx(isolated_workspace, synthetic_classification_csv):
    dm = DatasetManager(isolated_workspace)
    intake = dm.ingest_local_path(synthetic_classification_csv)
    ver = intake.version_record
    assert ver is not None
    profile = DatasetProfiler().profile_dataset(
        dm,
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        target_column="churn",
    )
    req = build_normalized_request(
        request_id="req_a24_001",
        version_record=ver,
        objective_original="Predict churn",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, profile)
    priv = PrivacyController(isolated_workspace, dm).assess_and_sanitize(
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        profile=profile,
    )
    return PlanningContext(
        user_request=req,
        dataset_profile=profile,
        task_assessment=task,
        privacy_assessment=priv,
    )


@pytest.mark.unit
def test_bounded_correction_recovers_first_and_rejects_exhausted_second(
    isolated_workspace, synthetic_classification_csv
) -> None:
    ctx = _setup_ctx(isolated_workspace, synthetic_classification_csv)
    invalid_1 = {
        "model_family": "linear",
        "estimator_id": "reg_ridge",  # Wrong task type -> correctable
        "numerical_step_ids": ["num_imputer_median", "scaler_standard"],
        "categorical_step_ids": ["cat_imputer_most_frequent", "encoder_onehot"],
        "primary_metric": "f1",
        "rationale": "Wrong estimator initially",
    }
    invalid_2 = {
        "model_family": "unknown",
        "estimator_id": "nonexistent_est",  # Unsupported -> correctable, will exhaust
        "numerical_step_ids": ["num_imputer_median"],
        "categorical_step_ids": ["cat_imputer_most_frequent", "encoder_onehot"],
        "primary_metric": "f1",
        "rationale": "Bad estimator",
    }
    fixed_1 = {
        "model_family": "linear",
        "estimator_id": "clf_logistic_regression",
        "numerical_step_ids": ["num_imputer_median", "scaler_standard"],
        "categorical_step_ids": ["cat_imputer_most_frequent", "encoder_onehot"],
        "primary_metric": "f1",
        "rationale": "Corrected to LogisticRegression",
    }
    still_bad_2 = dict(invalid_2)

    llm = _SeqLLMProvider(
        [
            {"strategies": [invalid_1, invalid_2]},
            fixed_1,
            still_bad_2,
        ]
    )
    planner = ExperimentPlanner(
        settings=AgentSettings(a2_max_correction_attempts=1),
        llm_provider=llm,
    )
    handoff = planner.generate_plans(
        ctx,
        PlanGenerationRequest(
            run_id="run_a24_001",
            request_id="req_a24_001",
            correlation_id="corr_a24_001",
            authorized_allowance=2,
            a1_approval_id="a1_app_001",
        ),
    )

    assert len(handoff.valid_plans) == 1
    recovered = handoff.valid_plans[0]
    assert recovered.plan_version == 2
    assert recovered.parent_plan_id is not None
    assert recovered.provenance.correction_count == 1

    assert len(handoff.rejected_plans) == 1
    rejected = handoff.rejected_plans[0]
    assert rejected.attempts_made == 2
    assert rejected.error.code == AgentErrorCode.CORRECTION_EXHAUSTED.value
    assert len(rejected.validation_history) == 2


@pytest.mark.unit
def test_allowance_exceeded_is_blocked(isolated_workspace, synthetic_classification_csv) -> None:
    ctx = _setup_ctx(isolated_workspace, synthetic_classification_csv)
    planner = ExperimentPlanner(settings=AgentSettings(a2_max_plans_per_request=2))
    with pytest.raises(AgentError) as exc:
        planner.generate_plans(
            ctx,
            PlanGenerationRequest(
                run_id="run_a24_002",
                request_id="req_a24_001",
                correlation_id="corr_a24_002",
                authorized_allowance=4,
                a1_approval_id="a1_app_002",
            ),
        )
    assert exc.value.error_info.code == AgentErrorCode.ALLOWANCE_EXCEEDED.value
