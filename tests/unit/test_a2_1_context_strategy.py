"""Tests for A2.1 — Planning Context Assembly & Strategy Generation (XIV-52)."""

from __future__ import annotations

import json

import pytest

from agentic_automl.agents import (
    AgentError,
    AgentErrorCode,
    ExperienceAdvisoryRef,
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


class _FakeLLMProvider(LLMProvider):
    def __init__(self, responses: list[dict]) -> None:
        super().__init__(LLMSettings())
        self._responses = list(responses)
        self.captured_requests = []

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
        self.captured_requests.append(request)
        payload = self._responses.pop(0)
        return ProviderCallOutput(
            text_content=json.dumps(payload),
            done=True,
            done_reason="stop",
            model_name=self._settings.model_name,
            model_digest="sha256:fake",
            runtime_version="0.40",
            prompt_tokens=120,
            completion_tokens=80,
            response_mode_used=response_mode,
        )


def _prepare_pii_context(isolated_workspace, synthetic_pii_csv):
    dm = DatasetManager(isolated_workspace)
    intake = dm.ingest_local_path(synthetic_pii_csv)
    assert intake.accepted and intake.version_record is not None
    ver = intake.version_record
    profile = DatasetProfiler().profile_dataset(
        dm,
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        target_column="approved",
    )
    user_req = build_normalized_request(
        request_id="req_a21_001",
        version_record=ver,
        objective_original="Predict approved binary outcome maximizing f1",
        target_column="approved",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task_assessment = TaskAnalyzer().assess(user_req, profile)
    priv_ctrl = PrivacyController(isolated_workspace, dm)
    priv_assessment = priv_ctrl.assess_and_sanitize(
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        profile=profile,
    )
    return dm, priv_ctrl, user_req, profile, task_assessment, priv_assessment


@pytest.mark.unit
def test_a2_1_privacy_boundary_grounding_and_advisory_experience(
    isolated_workspace, synthetic_pii_csv
) -> None:
    _, priv_ctrl, user_req, profile, task_assessment, priv_assessment = _prepare_pii_context(
        isolated_workspace, synthetic_pii_csv
    )
    fake_llm = _FakeLLMProvider(
        [
            {
                "strategies": [
                    {
                        "model_family": "linear",
                        "estimator_id": "clf_logistic_regression",
                        "estimator_params": {"max_iter": 1000},
                        "numerical_step_ids": ["num_imputer_median", "scaler_standard"],
                        "categorical_step_ids": ["cat_imputer_most_frequent", "encoder_onehot"],
                        "feature_selector_id": None,
                        "tuning_intensity": "light",
                        "suggested_max_trials": 3,
                        "primary_metric": "f1",
                        "metric_rationale": "Balanced classification metric",
                        "rationale": "Linear baseline grounded in sanitized profile",
                        "assumptions": ["Features are tabular"],
                    }
                ]
            }
        ]
    )

    exp_ref = ExperienceAdvisoryRef(
        source_experiment_id="exp_prior_001",
        similarity_score=0.82,
        note="Logistic regression worked well on similar small tabular data",
    )
    ctx = PlanningContext(
        user_request=user_req,
        dataset_profile=profile,
        task_assessment=task_assessment,
        privacy_assessment=priv_assessment,
        experience_refs=(exp_ref,),
    )
    planner = ExperimentPlanner(
        llm_provider=fake_llm,
        privacy_controller=priv_ctrl,
    )
    handoff = planner.generate_plans(
        ctx,
        PlanGenerationRequest(
            run_id="run_a21_001",
            request_id="req_a21_001",
            correlation_id="corr_a21_001",
            authorized_allowance=2,
            a1_approval_id="a1_app_001",
        ),
    )

    assert len(handoff.valid_plans) == 1
    assert handoff.valid_plans[0].provenance.experience_refs[0].advisory_only is True
    assert len(fake_llm.captured_requests) == 1
    sent_req = fake_llm.captured_requests[0]
    assert sent_req.contains_dataset_context is True
    assert sent_req.privacy_decision is not None
    combined_prompt = "\n".join(m.content for m in sent_req.messages)
    # Raw PII values and original sensitive column names MUST NOT appear in LLM prompt.
    assert "synthetic.user00@example.test" not in combined_prompt
    assert "555-0100" not in combined_prompt
    assert "email" not in combined_prompt.lower()
    assert "phone" not in combined_prompt.lower()


@pytest.mark.unit
def test_a2_1_rejects_blocked_d3_and_unapproved_privacy(
    isolated_workspace, synthetic_classification_csv
) -> None:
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
    user_req = build_normalized_request(
        request_id="req_a21_blk",
        version_record=ver,
        objective_original="Predict churn",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task_ok = TaskAnalyzer().assess(user_req, profile)
    priv_ctrl = PrivacyController(isolated_workspace, dm)
    priv_ok = priv_ctrl.assess_and_sanitize(
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        profile=profile,
    )
    priv_denied = priv_ok.model_copy(update={"llm_context_release_authorized": False})
    with pytest.raises(AgentError) as priv_exc:
        PlanningContext(
            user_request=user_req,
            dataset_profile=profile,
            task_assessment=task_ok,
            privacy_assessment=priv_denied,
        )
    assert priv_exc.value.error_info.code == AgentErrorCode.PRIVACY_VIOLATION.value

    # Blocked D3 must block planning context assembly.
    from agentic_automl.data import PlanningReadiness

    task_blocked = task_ok.model_copy(
        update={
            "planning_readiness": PlanningReadiness.BLOCKED,
            "is_planning_ready": False,
            "block_reasons": ("Missing target clarification",),
            "planning_guidance": None,
        }
    )
    with pytest.raises(AgentError) as d3_exc:
        PlanningContext(
            user_request=user_req,
            dataset_profile=profile,
            task_assessment=task_blocked,
            privacy_assessment=priv_ok,
        )
    assert d3_exc.value.error_info.code == AgentErrorCode.BLOCKED_BY_D3.value
