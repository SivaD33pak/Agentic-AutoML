"""T1.4 — Privacy, Planning, Memory & Mocked LLM Boundary Tests (XIV-152)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic_automl.agents import (
    AgentError,
    AgentErrorCode,
    AgentSettings,
    ExperimentOutcomeInput,
    ExperimentPlanner,
    FailureClass,
    PlanDiversityAnalyzer,
    PlanningContext,
    PlanValidator,
    PriorAttemptRecord,
    RevisionDecisionType,
    RevisionProposalGenerator,
)
from agentic_automl.agents.plan_schemas import (
    ExperimentPlan,
    PlanConstraints,
    PlanEvaluationStrategy,
    PlanFeatureStrategy,
    PlanGenerationRequest,
    PlanModelStrategy,
    PlanPreprocessingStrategy,
    PlanProvenance,
    PlanTuningIntent,
    TuningIntensity,
)
from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import BudgetReference, ErrorCategory, ErrorInfo
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.llm import (
    InferenceStatus,
    LLMProvider,
    LLMSettings,
    ModelAvailability,
    ReadinessReport,
    ResponseFormatMode,
    RuntimeStatus,
)
from agentic_automl.llm.provider import ProviderCallOutput
from agentic_automl.memory import (
    ExperienceAwarePlanner,
    ExperimentRepository,
    InfluenceLevel,
    MemoryAccessContext,
    MemoryPrivacyScope,
    SafeDatasetDescriptor,
)
from agentic_automl.memory.retrieval_schemas import (
    EvidenceStrength,
    EvidenceType,
    ExtractedKnowledgeItem,
    KnowledgeCategory,
)
from agentic_automl.pipelines import ColumnGroupSpec, EstimatorSpec, PipelineTaskType, StepSpec
from agentic_automl.privacy import DestinationKind, PrivacyController
from agentic_automl.sandbox import ExecutionOutcomeStatus
from agentic_automl.storage import sha256_bytes
from agentic_automl.training import TrainingJobStatus
from agentic_automl.training.schemas import MetricDirection


class _ScriptedMockLLM(LLMProvider):
    """Deterministic mock LLM emitting scripted malformed, unsupported, duplicate, or valid JSON."""

    def __init__(self, outputs: list[ProviderCallOutput | Exception]) -> None:
        super().__init__(LLMSettings())
        self._outputs = list(outputs)
        self.calls = 0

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
        self.calls += 1
        item = self._outputs.pop(0) if self._outputs else ProviderCallOutput(
            text_content="{bad_json",
            done=True,
            done_reason="stop",
            model_name=self._settings.model_name,
            model_digest="sha256:mock",
            runtime_version="0.40",
            prompt_tokens=10,
            completion_tokens=5,
            response_mode_used=response_mode,
        )
        if isinstance(item, Exception):
            raise item
        return item


def _setup_pii_context(
    workspace: ManagedWorkspace, csv_path: Path, *, target: str = "approved"
):
    dm = DatasetManager(workspace)
    intake = dm.ingest_local_path(csv_path)
    assert intake.version_record is not None
    ver = intake.version_record
    profile = DatasetProfiler().profile_dataset(
        dm, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column=target
    )
    req = build_normalized_request(
        request_id="req_t14",
        version_record=ver,
        objective_original="Predict approval outcome",
        target_column=target,
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, profile)
    priv = PrivacyController(workspace, dm)
    assessment = priv.assess_and_sanitize(
        dataset_id=ver.dataset_id, version_id=ver.version_id, profile=profile
    )
    return dm, ver, profile, req, task, priv, assessment


def test_d4_pii_sanitization_preserves_original_data_and_blocks_external_destination(
    isolated_workspace: ManagedWorkspace, synthetic_pii_csv: Path
) -> None:
    before_sha = sha256_bytes(synthetic_pii_csv.read_bytes()).digest
    dm, ver, profile, _, _, priv, assessment = _setup_pii_context(
        isolated_workspace, synthetic_pii_csv
    )
    after_sha = sha256_bytes(synthetic_pii_csv.read_bytes()).digest
    assert before_sha == after_sha

    assert assessment.llm_context_release_authorized is True
    assert assessment.sanitized_context is not None
    dumped = assessment.sanitized_context.model_dump_json()
    assert "synthetic.user00@example.test" not in dumped
    assert "555-0100" not in dumped

    # Stored workspace dataset CSV remains intact and unaltered
    stored_path = dm.resolve_version_file(ver.dataset_id, ver.version_id)
    assert "synthetic.user00@example.test" in stored_path.read_text(encoding="utf-8")

    # External LLM destination must be rejected
    ext_check = priv.revalidate_candidate_payload(
        profile=profile,
        assessment=assessment,
        destination_kind=DestinationKind.EXTERNAL_LLM,
        endpoint="https://api.example.com/v1",
        candidate_text=dumped,
    )
    assert ext_check.passed is False


def test_a2_a3_a4_validation_duplicate_rejection_and_bounded_revisions(
    isolated_workspace: ManagedWorkspace, synthetic_classification_csv: Path
) -> None:
    dm = DatasetManager(isolated_workspace)
    intake = dm.ingest_local_path(synthetic_classification_csv)
    assert intake.version_record is not None
    ver = intake.version_record
    profile = DatasetProfiler().profile_dataset(
        dm, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="churn"
    )
    req = build_normalized_request(
        request_id="req_t14_plan",
        version_record=ver,
        objective_original="Predict churn",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, profile)

    # Plan missing a feature column & using unlisted estimator fails PlanValidator
    priv_assessment = PrivacyController(isolated_workspace, dm).assess_and_sanitize(
        dataset_id=ver.dataset_id, version_id=ver.version_id, profile=profile
    )
    bad_plan = ExperimentPlan(
        plan_id="plan_bad_01",
        run_id="run_t14_01",
        task_id="task_t14_01",
        request_id="req_t14_plan",
        correlation_id="corr_t14_01",
        objective_reference="Predict churn",
        dataset_reference=profile.dataset_reference,
        target_column="churn",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        columns=ColumnGroupSpec(numerical_columns=("tenure_months",), categorical_columns=()),
        preprocessing=PlanPreprocessingStrategy(
            enabled=True,
            numerical_steps=(StepSpec(component_id="num_imputer_median"),),
            categorical_steps=(),
            rationale="Minimal numerical preprocessing",
        ),
        feature_processing=PlanFeatureStrategy(rationale="No extra feature selection"),
        model=PlanModelStrategy(
            model_family="custom",
            estimator=EstimatorSpec(component_id="custom_forbidden_est"),
            rationale="Attempt unlisted estimator",
        ),
        tuning=PlanTuningIntent(
            enabled=True,
            intensity=TuningIntensity.LIGHT,
            suggested_max_trials=50,
            rationale="Bounded light tuning",
        ),
        evaluation=PlanEvaluationStrategy(
            primary_metric="f1",
            direction=MetricDirection.MAXIMIZE,
            metric_rationale="F1 for binary churn",
        ),
        assumptions=("Synthetic tabular data",),
        rationale="Invalid test plan",
        provenance=PlanProvenance(
            profile_id=profile.profile_id,
            assessment_id=task.assessment_id,
            privacy_decision_id=priv_assessment.decision_id,
            registry_version="1.0",
            generation_source="deterministic",
        ),
    )
    rep = PlanValidator().validate(
        bad_plan,
        dataset_profile=profile,
        task_assessment=task,
        constraints=PlanConstraints(max_trials_per_candidate=3),
        budget_reference=BudgetReference(
            budget_id="b_t14", timeout_seconds=60.0, max_candidates=2, max_trials=3
        ),
    )
    assert rep.valid is False
    codes = {i.rule_code for i in rep.issues}
    assert "A2.UNASSIGNED_FEATURE_COLUMNS" in codes
    assert "A2.UNSUPPORTED_ESTIMATOR" in codes

    # Near-duplicate detection in A3
    valid_plan = ExperimentPlan(
        plan_id="plan_ok_01",
        run_id="run_t14_01",
        task_id="task_t14_01",
        request_id="req_t14_plan",
        correlation_id="corr_t14_01",
        objective_reference="Predict churn",
        dataset_reference=profile.dataset_reference,
        target_column="churn",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        columns=ColumnGroupSpec(
            numerical_columns=("tenure_months", "monthly_spend"),
            categorical_columns=("plan_tier", "region"),
        ),
        preprocessing=PlanPreprocessingStrategy(
            enabled=True,
            numerical_steps=(
                StepSpec(component_id="num_imputer_median"),
                StepSpec(component_id="scaler_standard"),
            ),
            categorical_steps=(
                StepSpec(component_id="cat_imputer_most_frequent"),
                StepSpec(component_id="encoder_onehot", params={"sparse_output": False}),
            ),
            rationale="Standard scaling and one-hot encoding",
        ),
        feature_processing=PlanFeatureStrategy(rationale="Keep all preprocessed features"),
        model=PlanModelStrategy(
            model_family="linear",
            estimator=EstimatorSpec(component_id="clf_logistic_regression"),
            rationale="Linear baseline",
        ),
        tuning=PlanTuningIntent(
            enabled=False,
            intensity=TuningIntensity.NONE,
            suggested_max_trials=1,
            rationale="Fixed single baseline fit",
        ),
        evaluation=PlanEvaluationStrategy(
            primary_metric="f1",
            direction=MetricDirection.MAXIMIZE,
            metric_rationale="F1 for binary churn",
        ),
        assumptions=("Synthetic tabular data",),
        rationale="Valid baseline",
        provenance=PlanProvenance(
            profile_id=profile.profile_id,
            assessment_id=task.assessment_id,
            privacy_decision_id=priv_assessment.decision_id,
            registry_version="1.0",
            generation_source="deterministic",
        ),
    )
    dup_plan = valid_plan.model_copy(update={"plan_id": "plan_ok_02"})
    retained, div, rejections = PlanDiversityAnalyzer(AgentSettings()).deduplicate(
        [valid_plan, dup_plan]
    )
    assert len(retained) == 1
    assert len(div.retained_plan_ids) == 1
    assert len(rejections) == 1

    # A4 stops after repeated equivalent failures or revision cap
    reviser = RevisionProposalGenerator(settings=AgentSettings())
    outcome = ExperimentOutcomeInput(
        run_id="run_t14_01",
        correlation_id="corr_t14_01",
        candidate_id="cand_01",
        plan_id="plan_ok_01",
        estimator_id="clf_logistic_regression",
        source_domain="M1",
        sandbox_status=ExecutionOutcomeStatus.CANDIDATE_FAILED,
        training_status=TrainingJobStatus.FIT_FAILED,
        error=ErrorInfo(
            code="M1.FIT_FAILED",
            message="Solver failed",
            category=ErrorCategory.EXECUTION,
            producer="M1",
        ),
    )
    prop_over_budget = reviser.propose_revision(
        outcome=outcome,
        current_plan=valid_plan,
        dataset_profile=profile,
        task_assessment=task,
        privacy_assessment=PrivacyController(isolated_workspace, dm).assess_and_sanitize(
            dataset_id=ver.dataset_id, version_id=ver.version_id, profile=profile
        ),
        prior_attempts=(
            PriorAttemptRecord(
                revision_number=1,
                candidate_id="cand_00",
                plan_id="plan_00",
                estimator_id="clf_logistic_regression",
                failure_class=FailureClass.TRAINING_FAILURE,
            ),
        ),
        revision_number=4,
        max_revisions_allowed=3,
        remaining_budget_seconds=30.0,
        remaining_experiments=2,
    )
    assert prop_over_budget.decision == RevisionDecisionType.STOP


def test_e3_experience_cannot_bypass_allowlist_or_constraints_and_ablation_flag(
    isolated_workspace: ManagedWorkspace, synthetic_classification_csv: Path
) -> None:
    _, ver, profile, _, task, _, _ = _setup_pii_context(
        isolated_workspace, synthetic_classification_csv, target="churn"
    )
    repo = ExperimentRepository(isolated_workspace)
    try:
        planner = ExperienceAwarePlanner(repository=repo)
        # Unlisted estimator in extracted item must be rejected by E3 applicability check
        unlisted_item = ExtractedKnowledgeItem(
            experience_id="k_bad_01",
            category=KnowledgeCategory.SUCCESSFUL_STRATEGY,
            evidence_type=EvidenceType.OBSERVED_RESULT,
            evidence_strength=EvidenceStrength.STRONG,
            title="Unlisted estimator item",
            summary="Synthetic bad item referencing unlisted estimator",
            supporting_run_ids=("run_prev_1",),
            supporting_experiment_ids=("exp_prev_1",),
            estimator_id="unlisted_catboost_model",
            applicable_task_types=("binary_classification",),
            privacy_scope=MemoryPrivacyScope.PRIVATE,
            sanitized_verified=True,
        )
        app = planner.assess_applicability(
            unlisted_item,
            case_map={},
            task_type="binary_classification",
            descriptor=SafeDatasetDescriptor.from_dataset_profile(profile),
            constraints=PlanConstraints(forbidden_estimators=("clf_knn",)),
        )
        assert app.pipeline_compatible is False
        assert app.recommended_influence == InfluenceLevel.IGNORE

        # Ablation toggle disables E2/E3 influence cleanly while E1 repository stays usable
        bundle = planner.build_planning_bundle(
            run_id="run_ablation_check",
            task_type="binary_classification",
            dataset_profile=profile,
            access_context=MemoryAccessContext(user_id="u_t14", project_id="proj_t14"),
            disable_memory_influence=True,
        )
        assert bundle.ablation_disabled is True
        assert bundle.a2_advisory_refs == ()
        assert bundle.a3_signals == ()
    finally:
        repo.close()


def test_f2_a2_mocked_llm_malformed_unsupported_timeout_fallback(
    isolated_workspace: ManagedWorkspace, synthetic_pii_csv: Path
) -> None:
    _, ver, profile, req, task, priv, assessment = _setup_pii_context(
        isolated_workspace, synthetic_pii_csv
    )
    ctx = PlanningContext(
        user_request=req,
        dataset_profile=profile,
        task_assessment=task,
        privacy_assessment=assessment,
    )
    gen_req = PlanGenerationRequest(
        request_id="req_gen_t14",
        run_id="run_t14_llm",
        correlation_id="corr_t14_llm",
        authorized_allowance=2,
        a1_approval_id="a1_auth_t14_001",
        budget_reference=BudgetReference(
            budget_id="b_llm", timeout_seconds=60.0, max_candidates=2, max_trials=4
        ),
    )

    # 1. Malformed JSON fails loudly with structured AgentError; no-LLM planner falls back cleanly
    bad_llm = _ScriptedMockLLM(
        [
            ProviderCallOutput(
                text_content="{not_valid_json",
                done=True,
                done_reason="stop",
                model_name="qwen2.5:3b",
                model_digest="sha256:mock",
                runtime_version="0.40",
                prompt_tokens=10,
                completion_tokens=5,
                response_mode_used=ResponseFormatMode.JSON_SCHEMA,
            ),
            TimeoutError("simulated local timeout"),
        ]
    )
    planner = ExperimentPlanner(
        settings=AgentSettings(a2_max_correction_attempts=1),
        llm_provider=bad_llm,
        privacy_controller=priv,
    )
    with pytest.raises(AgentError) as exc_bad_llm:
        planner.generate_plans(ctx, gen_req)
    assert exc_bad_llm.value.error_info.code == AgentErrorCode.GENERATION_FAILED.value

    fallback_planner = ExperimentPlanner(
        settings=AgentSettings(a2_max_correction_attempts=1),
        llm_provider=None,
        privacy_controller=priv,
    )
    handoff = fallback_planner.generate_plans(ctx, gen_req)
    assert len(handoff.valid_plans) >= 1
    assert all(p.provenance.generation_source == "deterministic" for p in handoff.valid_plans)

    # 2. LLM emits unsupported estimator first, then valid repaired JSON on correction
    repair_llm = _ScriptedMockLLM(
        [
            ProviderCallOutput(
                text_content=json.dumps(
                    {
                        "strategies": [
                            {
                                "model_family": "unknown",
                                "estimator_id": "nonexistent_estimator",
                                "numerical_step_ids": ["num_imputer_median"],
                                "categorical_step_ids": [
                                    "cat_imputer_most_frequent",
                                    "encoder_onehot",
                                ],
                                "primary_metric": "f1",
                                "rationale": "Bad estimator",
                            }
                        ]
                    }
                ),
                done=True,
                done_reason="stop",
                model_name="qwen2.5:3b",
                model_digest="sha256:mock",
                runtime_version="0.40",
                prompt_tokens=10,
                completion_tokens=5,
                response_mode_used=ResponseFormatMode.JSON_SCHEMA,
            ),
            ProviderCallOutput(
                text_content=json.dumps(
                    {
                        "model_family": "linear",
                        "estimator_id": "clf_logistic_regression",
                        "numerical_step_ids": ["num_imputer_median", "scaler_standard"],
                        "categorical_step_ids": ["cat_imputer_most_frequent", "encoder_onehot"],
                        "primary_metric": "f1",
                        "rationale": "Repaired linear baseline",
                    }
                ),
                done=True,
                done_reason="stop",
                model_name="qwen2.5:3b",
                model_digest="sha256:mock",
                runtime_version="0.40",
                prompt_tokens=10,
                completion_tokens=5,
                response_mode_used=ResponseFormatMode.JSON_SCHEMA,
            ),
        ]
    )
    repair_planner = ExperimentPlanner(
        settings=AgentSettings(a2_max_correction_attempts=1),
        llm_provider=repair_llm,
        privacy_controller=priv,
    )
    repaired_handoff = repair_planner.generate_plans(ctx, gen_req)
    assert len(repaired_handoff.valid_plans) >= 1
    assert repair_llm.calls >= 2
    assert InferenceStatus.SUCCEEDED.value == "succeeded"
