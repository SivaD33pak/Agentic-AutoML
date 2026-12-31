"""A4.1–A4.3 — Outcome diagnosis, revision decision policy, and targeted proposal builder."""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from collections.abc import Sequence

from agentic_automl.agents.errors import AgentError, AgentErrorCode, make_agent_error
from agentic_automl.agents.plan_schemas import (
    ExperimentPlan,
    PlanConstraints,
    PlanModelStrategy,
    PlanPreprocessingStrategy,
    PlanProvenance,
    PlanTuningIntent,
    TuningIntensity,
)
from agentic_automl.agents.plan_validation import PlanValidator
from agentic_automl.agents.revision_schemas import (
    SUPPORTED_OUTCOME_VERSIONS,
    ExperimentOutcomeInput,
    FailureClass,
    FailureSignature,
    OutcomeDiagnosis,
    PriorAttemptRecord,
    ProposedPlanChange,
    ReplacementGuidance,
    RevisionDecisionType,
    RevisionProposal,
    RevisionRoutingPath,
)
from agentic_automl.agents.settings import AgentSettings
from agentic_automl.contracts import BudgetReference, ErrorCategory
from agentic_automl.data import DatasetProfile, TaskUnderstandingAssessment
from agentic_automl.llm import (
    InferenceRequest,
    InferenceStatus,
    LLMMessage,
    LLMProvider,
    MessageRole,
    ResponseFormatMode,
    StructuredOutputSpec,
)
from agentic_automl.pipelines import EstimatorSpec, StepSpec
from agentic_automl.privacy import PrivacyAssessment
from agentic_automl.sandbox import ExecutionOutcomeStatus
from agentic_automl.training import TrainingJobStatus


def _compute_signature_hash(
    *,
    failure_class: FailureClass,
    error_code: str | None,
    estimator_id: str,
    pipeline_config_hash: str | None,
) -> str:
    payload = {
        "failure_class": failure_class.value,
        "error_code": error_code or "none",
        "estimator_id": estimator_id,
        "pipeline_config_hash": pipeline_config_hash or "none",
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class OutcomeDiagnoser:
    """A4.1 deterministic outcome intake and failure diagnosis with optional bounded LLM note."""

    def __init__(
        self,
        *,
        settings: AgentSettings | None = None,
        llm_provider: LLMProvider | None = None,
    ) -> None:
        self._settings = settings if settings is not None else AgentSettings()
        self._llm = llm_provider

    def _optional_llm_interpretation(
        self,
        *,
        outcome: ExperimentOutcomeInput,
        failure_class: FailureClass,
        privacy_assessment: PrivacyAssessment | None,
        budget_reference: BudgetReference | None,
    ) -> str | None:
        if (
            not self._settings.a4_enable_llm_diagnosis
            or self._llm is None
            or privacy_assessment is None
            or not privacy_assessment.llm_context_release_authorized
        ):
            return None
        schema = {
            "type": "object",
            "required": ["diagnostic_note"],
            "properties": {"diagnostic_note": {"type": "string"}},
            "additionalProperties": False,
        }
        req = InferenceRequest(
            request_id=f"req_a4_diag_{outcome.candidate_id}",
            run_id=outcome.run_id,
            correlation_id=outcome.correlation_id,
            requester="A4.outcome_diagnoser",
            messages=(
                LLMMessage(
                    role=MessageRole.SYSTEM,
                    content=(
                        "Provide a brief ML planning note for a deterministic failure diagnosis."
                    ),
                ),
                LLMMessage(
                    role=MessageRole.USER,
                    content=(
                        f"failure_class={failure_class.value}, estimator={outcome.estimator_id}, "
                        f"metric={outcome.primary_metric_name}, score={outcome.primary_score}, "
                        f"overfit_gap={outcome.overfit_gap}"
                    ),
                ),
            ),
            response_format=StructuredOutputSpec(
                mode=ResponseFormatMode.JSON_SCHEMA,
                schema_name="a4.diagnostic_note",
                schema_version="1.0",
                json_schema=schema,
                allow_json_mode_fallback=True,
            ),
            budget=budget_reference,
            contains_dataset_context=True,
            privacy_decision=privacy_assessment.to_f3_decision_reference(),
        )
        resp = self._llm.infer(req)
        if resp.status == InferenceStatus.SUCCEEDED and resp.parsed_json is not None:
            note = resp.parsed_json.get("diagnostic_note")
            if isinstance(note, str) and note.strip():
                return note.strip()[:512]
        return None

    def diagnose(
        self,
        outcome: ExperimentOutcomeInput,
        *,
        privacy_assessment: PrivacyAssessment | None = None,
        budget_reference: BudgetReference | None = None,
    ) -> OutcomeDiagnosis:
        """Validate outcome contract and classify failures with explicit evidence links."""
        if outcome.outcome_version not in SUPPORTED_OUTCOME_VERSIONS:
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.UNSUPPORTED_OUTCOME_VERSION,
                    f"Unsupported outcome_version '{outcome.outcome_version}'",
                    category=ErrorCategory.CONTRACT,
                    run_id=outcome.run_id,
                    correlation_id=outcome.correlation_id,
                )
            )

        err_code = outcome.error.code if outcome.error is not None else None
        sbx = outcome.sandbox_status
        trn = outcome.training_status

        evidence_refs: list[str] = [
            f"source={outcome.source_domain}",
            f"candidate={outcome.candidate_id}",
            f"plan={outcome.plan_id}",
        ]
        if outcome.experiment_id:
            evidence_refs.append(f"experiment={outcome.experiment_id}")
        if err_code:
            evidence_refs.append(f"error_code={err_code}")

        has_finite_score = (
            outcome.primary_score is not None and math.isfinite(outcome.primary_score)
        )
        eval_valid = (
            trn in {TrainingJobStatus.SUCCEEDED, TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE}
            and has_finite_score
            and not outcome.invalid_prediction_detected
            and sbx in {None, ExecutionOutcomeStatus.SUCCEEDED}
        )

        is_transient = False
        is_correctable = False

        if trn == TrainingJobStatus.CANCELLED or sbx == ExecutionOutcomeStatus.CANCELLED:
            failure_class = FailureClass.CANCELLED
            summary = "Execution was cancelled before completion."
        elif sbx in {
            ExecutionOutcomeStatus.INFRASTRUCTURE_FAILED,
            ExecutionOutcomeStatus.CLEANUP_FAILED,
        } or err_code in {
            "M1.SANDBOX_FAILED",
            "P4.SANDBOX_INFRASTRUCTURE_FAILED",
            "P4.IMAGE_UNAVAILABLE",
        }:
            failure_class = FailureClass.TRANSIENT_INFRASTRUCTURE
            is_transient = True
            summary = (
                outcome.error.message
                if outcome.error is not None
                else "Sandbox infrastructure failure prevented execution."
            )
        elif sbx in {
            ExecutionOutcomeStatus.POLICY_REJECTED,
            ExecutionOutcomeStatus.VALIDATION_REJECTED,
        } or err_code in {"P4.POLICY_REJECTED", "P4.ML_INTEGRITY_FAILED"}:
            failure_class = FailureClass.VALIDATION_OR_SECURITY_REJECTED
            is_correctable = sbx == ExecutionOutcomeStatus.VALIDATION_REJECTED
            summary = (
                outcome.error.message
                if outcome.error is not None
                else "Deterministic P4 validation or security policy rejected candidate."
            )
        elif trn in {TrainingJobStatus.TIMEOUT, TrainingJobStatus.RESOURCE_EXHAUSTED} or sbx in {
            ExecutionOutcomeStatus.TIMED_OUT,
            ExecutionOutcomeStatus.RESOURCE_LIMIT_TERMINATED,
        }:
            failure_class = FailureClass.RESOURCE_EXHAUSTION
            is_correctable = True
            summary = (
                outcome.error.message
                if outcome.error is not None
                else "Candidate exhausted execution time or memory/CPU limits."
            )
        elif trn in {TrainingJobStatus.INVALID_CONFIG, TrainingJobStatus.INCOMPATIBLE_INPUT}:
            failure_class = FailureClass.INVALID_CONFIGURATION
            is_correctable = True
            summary = (
                outcome.error.message
                if outcome.error is not None
                else "Invalid or incompatible pipeline configuration."
            )
        elif trn in {
            TrainingJobStatus.FIT_FAILED,
            TrainingJobStatus.METRIC_FAILED,
            TrainingJobStatus.FINAL_TEST_UNAUTHORIZED,
        } or sbx == ExecutionOutcomeStatus.CANDIDATE_FAILED:
            failure_class = FailureClass.TRAINING_FAILURE
            is_correctable = trn != TrainingJobStatus.FINAL_TEST_UNAUTHORIZED
            summary = (
                outcome.error.message
                if outcome.error is not None
                else "Model training or metric computation failed inside sandbox."
            )
        elif not eval_valid:
            failure_class = FailureClass.INCOMPLETE_OR_INVALID_EVIDENCE
            is_correctable = True
            summary = (
                "Evaluation metrics are incomplete, missing, or invalid; cannot serve as "
                "authoritative performance evidence."
            )
        elif (
            outcome.overfit_warning
            and outcome.overfit_gap is not None
            and outcome.overfit_gap >= self._settings.a4_overfit_gap_refine_threshold
        ):
            failure_class = FailureClass.OVERFITTING_DETECTED
            is_correctable = True
            evidence_refs.append(f"overfit_gap={outcome.overfit_gap:.4f}")
            summary = (
                f"Valid evaluation shows overfitting (train-val gap={outcome.overfit_gap:.4f} >= "
                f"{self._settings.a4_overfit_gap_refine_threshold:.2f})."
            )
        elif trn == TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE or outcome.poor_performance:
            failure_class = FailureClass.POOR_PERFORMANCE
            is_correctable = True
            evidence_refs.append(f"score={outcome.primary_score}")
            summary = (
                f"Candidate fitted cleanly but achieved poor validation score "
                f"({outcome.primary_metric_name}={outcome.primary_score})."
            )
        else:
            failure_class = FailureClass.NONE_HEALTHY
            evidence_refs.append(f"score={outcome.primary_score}")
            summary = (
                f"Valid evaluation succeeded ({outcome.primary_metric_name}="
                f"{outcome.primary_score})."
            )

        sig = None
        if failure_class != FailureClass.NONE_HEALTHY:
            sig = FailureSignature(
                signature_hash=_compute_signature_hash(
                    failure_class=failure_class,
                    error_code=err_code,
                    estimator_id=outcome.estimator_id,
                    pipeline_config_hash=outcome.pipeline_config_hash,
                ),
                failure_class=failure_class,
                error_code=err_code,
                estimator_id=outcome.estimator_id,
                pipeline_config_hash=outcome.pipeline_config_hash,
                key_reason=summary[:256],
            )

        llm_note = self._optional_llm_interpretation(
            outcome=outcome,
            failure_class=failure_class,
            privacy_assessment=privacy_assessment,
            budget_reference=budget_reference,
        )

        return OutcomeDiagnosis(
            run_id=outcome.run_id,
            correlation_id=outcome.correlation_id,
            candidate_id=outcome.candidate_id,
            plan_id=outcome.plan_id,
            experiment_id=outcome.experiment_id,
            failure_class=failure_class,
            evaluation_evidence_valid=eval_valid,
            is_transient_infrastructure=is_transient,
            is_correctable=is_correctable,
            failure_signature=sig,
            evidence_refs=tuple(evidence_refs),
            summary=summary[:512],
            llm_interpretation_note=llm_note,
        )


class RevisionDecisionPolicy:
    """A4.2 deterministic policy choosing RETAIN, REFINE, REPLACE, or STOP."""

    def __init__(self, settings: AgentSettings | None = None) -> None:
        self._settings = settings if settings is not None else AgentSettings()

    def decide(
        self,
        diagnosis: OutcomeDiagnosis,
        *,
        prior_attempts: Sequence[PriorAttemptRecord] = (),
        revision_number: int = 1,
        max_revisions_allowed: int | None = None,
        remaining_budget_seconds: float = 120.0,
        remaining_experiments: int = 5,
    ) -> tuple[RevisionDecisionType, str, bool, str | None]:
        """Return (decision, rationale, repeated_failure_detected, stop_reason)."""
        max_rev = (
            max_revisions_allowed
            if max_revisions_allowed is not None
            else self._settings.a4_max_revisions_per_candidate
        )

        if diagnosis.failure_class == FailureClass.NONE_HEALTHY:
            return (
                RevisionDecisionType.RETAIN,
                "Candidate produced valid healthy evaluation results; "
                "retain without unnecessary mutation.",
                False,
                None,
            )

        if diagnosis.failure_class == FailureClass.CANCELLED:
            reason = "Candidate execution was cancelled; stop further revision."
            return RevisionDecisionType.STOP, reason, False, reason

        if diagnosis.failure_class == FailureClass.TRANSIENT_INFRASTRUCTURE:
            reason = (
                "Transient infrastructure/sandbox failure is not a modeling defect; "
                "stop strategy revision and defer transport handling to A1."
            )
            return RevisionDecisionType.STOP, reason, False, reason

        if (
            diagnosis.failure_class == FailureClass.VALIDATION_OR_SECURITY_REJECTED
            and not diagnosis.is_correctable
        ):
            reason = "Security or integrity policy rejection is non-correctable; stop candidate."
            return RevisionDecisionType.STOP, reason, False, reason

        if revision_number > max_rev or remaining_experiments <= 0 or (
            remaining_budget_seconds < self._settings.a3_min_seconds_per_candidate
        ):
            reason = (
                f"Bounded revision/budget ceiling reached (revision={revision_number}/{max_rev}, "
                f"remaining_seconds={remaining_budget_seconds:.1f}s, "
                f"remaining_experiments={remaining_experiments})."
            )
            return RevisionDecisionType.STOP, reason, False, reason

        # Repeated equivalent-failure detection.
        repeated = False
        if diagnosis.failure_signature is not None:
            sig_hash = diagnosis.failure_signature.signature_hash
            repeated = any(att.signature_hash == sig_hash for att in prior_attempts)

        if repeated:
            already_replaced = any(
                att.decision == RevisionDecisionType.REPLACE for att in prior_attempts
            )
            if already_replaced:
                reason = (
                    "Equivalent failure persisted even after strategy replacement; "
                    "stopping to prevent unproductive loop."
                )
                return RevisionDecisionType.STOP, reason, True, reason
            return (
                RevisionDecisionType.REPLACE,
                "Repeated equivalent failure signature detected; replace strategy via A2/A3.",
                True,
                None,
            )

        if diagnosis.failure_class in {
            FailureClass.INVALID_CONFIGURATION,
            FailureClass.TRAINING_FAILURE,
            FailureClass.RESOURCE_EXHAUSTION,
            FailureClass.OVERFITTING_DETECTED,
            FailureClass.VALIDATION_OR_SECURITY_REJECTED,
        } and diagnosis.is_correctable:
            return (
                RevisionDecisionType.REFINE,
                f"Targeted Path A refinement justified by {diagnosis.failure_class.value}.",
                False,
                None,
            )

        if diagnosis.failure_class in {
            FailureClass.POOR_PERFORMANCE,
            FailureClass.INCOMPLETE_OR_INVALID_EVIDENCE,
        }:
            return (
                RevisionDecisionType.REPLACE,
                f"Strategy replacement via Path B justified by {diagnosis.failure_class.value}.",
                False,
                None,
            )

        stop_msg = "No productive revision path supported by available evidence."
        return RevisionDecisionType.STOP, stop_msg, False, stop_msg


class RevisionProposalGenerator:
    """A4.3 minimal, evidence-based targeted revision & Path B replacement generator."""

    def __init__(
        self,
        *,
        settings: AgentSettings | None = None,
        diagnoser: OutcomeDiagnoser | None = None,
        policy: RevisionDecisionPolicy | None = None,
        validator: PlanValidator | None = None,
    ) -> None:
        self._settings = settings if settings is not None else AgentSettings()
        self._diagnoser = (
            diagnoser if diagnoser is not None else OutcomeDiagnoser(settings=self._settings)
        )
        self._policy = (
            policy if policy is not None else RevisionDecisionPolicy(settings=self._settings)
        )
        self._validator = validator if validator is not None else PlanValidator()

    def _build_targeted_refinement(
        self,
        current_plan: ExperimentPlan,
        diagnosis: OutcomeDiagnosis,
        outcome: ExperimentOutcomeInput,
        *,
        dataset_profile: DatasetProfile,
        task_assessment: TaskUnderstandingAssessment,
    ) -> tuple[ExperimentPlan | None, tuple[ProposedPlanChange, ...], str]:
        est_id = current_plan.model.estimator.component_id
        params = dict(current_plan.model.estimator.params)
        num_steps = list(current_plan.preprocessing.numerical_steps)
        cat_steps = list(current_plan.preprocessing.categorical_steps)
        tuning = current_plan.tuning
        changes: list[ProposedPlanChange] = []

        if diagnosis.failure_class == FailureClass.OVERFITTING_DETECTED:
            if est_id in {
                "clf_decision_tree",
                "reg_decision_tree",
                "clf_random_forest",
                "reg_random_forest",
                "clf_extra_trees",
                "reg_extra_trees",
            }:
                prev_depth = params.get("max_depth")
                new_depth = 5 if prev_depth is None else max(2, int(prev_depth) - 3)
                params["max_depth"] = new_depth
                params["min_samples_leaf"] = max(5, int(params.get("min_samples_leaf", 1)))
                changes.append(
                    ProposedPlanChange(
                        target_dimension="model.estimator.params",
                        previous_value=f"max_depth={prev_depth}",
                        proposed_value=(
                            f"max_depth={new_depth}, "
                            f"min_samples_leaf={params['min_samples_leaf']}"
                        ),
                        evidence=diagnosis.summary,
                    )
                )
            elif est_id in {"clf_logistic_regression", "clf_svc", "reg_svr"}:
                prev_c = float(params.get("C", 1.0))
                new_c = round(max(0.01, prev_c * 0.25), 4)
                params["C"] = new_c
                changes.append(
                    ProposedPlanChange(
                        target_dimension="model.estimator.params.C",
                        previous_value=f"C={prev_c}",
                        proposed_value=f"C={new_c}",
                        evidence=diagnosis.summary,
                    )
                )
            elif est_id in {"clf_hist_gradient_boosting", "reg_hist_gradient_boosting"}:
                prev_reg = float(params.get("l2_regularization", 0.0))
                new_reg = round(max(1.0, prev_reg + 2.0), 2)
                params["l2_regularization"] = new_reg
                changes.append(
                    ProposedPlanChange(
                        target_dimension="model.estimator.params.l2_regularization",
                        previous_value=f"l2_regularization={prev_reg}",
                        proposed_value=f"l2_regularization={new_reg}",
                        evidence=diagnosis.summary,
                    )
                )
            elif est_id == "reg_ridge":
                prev_a = float(params.get("alpha", 1.0))
                new_a = round(prev_a * 5.0, 4)
                params["alpha"] = new_a
                changes.append(
                    ProposedPlanChange(
                        target_dimension="model.estimator.params.alpha",
                        previous_value=f"alpha={prev_a}",
                        proposed_value=f"alpha={new_a}",
                        evidence=diagnosis.summary,
                    )
                )
        elif diagnosis.failure_class == FailureClass.RESOURCE_EXHAUSTION:
            if "n_estimators" in params or est_id in {
                "clf_random_forest",
                "reg_random_forest",
                "clf_extra_trees",
                "reg_extra_trees",
            }:
                prev_n = int(params.get("n_estimators", 100))
                new_n = max(15, prev_n // 2)
                params["n_estimators"] = new_n
                changes.append(
                    ProposedPlanChange(
                        target_dimension="model.estimator.params.n_estimators",
                        previous_value=str(prev_n),
                        proposed_value=str(new_n),
                        evidence=diagnosis.summary,
                    )
                )
            elif est_id in {"clf_hist_gradient_boosting", "reg_hist_gradient_boosting"}:
                prev_it = int(params.get("max_iter", 100))
                new_it = max(20, prev_it // 2)
                params["max_iter"] = new_it
                changes.append(
                    ProposedPlanChange(
                        target_dimension="model.estimator.params.max_iter",
                        previous_value=str(prev_it),
                        proposed_value=str(new_it),
                        evidence=diagnosis.summary,
                    )
                )
            if tuning.suggested_max_trials > 2:
                new_trials = max(2, tuning.suggested_max_trials // 2)
                changes.append(
                    ProposedPlanChange(
                        target_dimension="tuning.suggested_max_trials",
                        previous_value=str(tuning.suggested_max_trials),
                        proposed_value=str(new_trials),
                        evidence="Reduce HPO trial count under resource pressure.",
                    )
                )
                tuning = PlanTuningIntent(
                    enabled=tuning.enabled,
                    intensity=TuningIntensity.LIGHT,
                    suggested_max_trials=new_trials,
                    sampler=tuning.sampler,
                    param_focus=tuning.param_focus,
                    rationale="Reduced trials after resource exhaustion.",
                )
        else:
            # Fix missing preprocessing / convergence issues while preserving estimator family.
            step_ids_num = [s.component_id for s in num_steps]
            if current_plan.columns.numerical_columns and not any(
                "imputer" in sid for sid in step_ids_num
            ):
                num_steps.insert(0, StepSpec(component_id="num_imputer_median"))
                changes.append(
                    ProposedPlanChange(
                        target_dimension="preprocessing.numerical_steps",
                        previous_value=str(step_ids_num),
                        proposed_value=str([s.component_id for s in num_steps]),
                        evidence=diagnosis.summary,
                    )
                )
            if (
                current_plan.columns.numerical_columns
                and est_id in {
                    "clf_logistic_regression",
                    "clf_svc",
                    "clf_knn",
                    "reg_ridge",
                    "reg_lasso",
                    "reg_svr",
                    "reg_knn",
                }
                and not any("scaler" in sid for sid in step_ids_num)
            ):
                num_steps.append(StepSpec(component_id="scaler_standard"))
                changes.append(
                    ProposedPlanChange(
                        target_dimension="preprocessing.numerical_steps",
                        previous_value=str(step_ids_num),
                        proposed_value=str([s.component_id for s in num_steps]),
                        evidence="Add StandardScaler for scale-sensitive estimator.",
                    )
                )
            if not changes and est_id == "clf_logistic_regression":
                prev_it = int(params.get("max_iter", 1000))
                new_it = min(5000, prev_it * 2)
                params["max_iter"] = new_it
                changes.append(
                    ProposedPlanChange(
                        target_dimension="model.estimator.params.max_iter",
                        previous_value=str(prev_it),
                        proposed_value=str(new_it),
                        evidence=diagnosis.summary,
                    )
                )

        if not changes:
            return None, (), "No safe minimal Path A refinement is applicable for this failure."

        revised = current_plan.model_copy(
            update={
                "plan_id": f"{current_plan.plan_id}_r{current_plan.plan_version + 1}",
                "plan_version": current_plan.plan_version + 1,
                "parent_plan_id": current_plan.plan_id,
                "preprocessing": PlanPreprocessingStrategy(
                    enabled=bool(num_steps or cat_steps),
                    numerical_steps=tuple(num_steps),
                    categorical_steps=tuple(cat_steps),
                    rationale=current_plan.preprocessing.rationale,
                ),
                "model": PlanModelStrategy(
                    model_family=current_plan.model.model_family,
                    estimator=EstimatorSpec(component_id=est_id, params=params),
                    rationale=current_plan.model.rationale,
                ),
                "tuning": tuning,
                "provenance": PlanProvenance(
                    profile_id=current_plan.provenance.profile_id,
                    assessment_id=current_plan.provenance.assessment_id,
                    privacy_decision_id=current_plan.provenance.privacy_decision_id,
                    registry_version=current_plan.provenance.registry_version,
                    generation_source="corrected",
                    generation_attempt=current_plan.provenance.generation_attempt,
                    correction_count=current_plan.provenance.correction_count + 1,
                    experience_refs=current_plan.provenance.experience_refs,
                ),
            }
        )

        val = self._validator.validate(
            revised,
            dataset_profile=dataset_profile,
            task_assessment=task_assessment,
        )
        if not val.valid:
            return (
                None,
                tuple(changes),
                "Proposed Path A refinement failed deterministic validation: "
                + "; ".join(i.message for i in val.issues),
            )
        return (
            revised,
            tuple(changes),
            f"Targeted refinement preserves '{est_id}' while adjusting implicated components.",
        )

    def propose_revision(
        self,
        *,
        outcome: ExperimentOutcomeInput,
        current_plan: ExperimentPlan,
        dataset_profile: DatasetProfile,
        task_assessment: TaskUnderstandingAssessment,
        privacy_assessment: PrivacyAssessment | None = None,
        budget_reference: BudgetReference | None = None,
        prior_attempts: Sequence[PriorAttemptRecord] = (),
        revision_number: int = 1,
        max_revisions_allowed: int | None = None,
        remaining_budget_seconds: float = 120.0,
        remaining_experiments: int = 5,
    ) -> RevisionProposal:
        """Diagnose outcome, apply policy, and emit a bounded Path A/B RevisionProposal."""
        diagnosis = self._diagnoser.diagnose(
            outcome,
            privacy_assessment=privacy_assessment,
            budget_reference=budget_reference,
        )
        max_rev = (
            max_revisions_allowed
            if max_revisions_allowed is not None
            else self._settings.a4_max_revisions_per_candidate
        )
        decision, rationale, repeated, stop_reason = self._policy.decide(
            diagnosis,
            prior_attempts=prior_attempts,
            revision_number=revision_number,
            max_revisions_allowed=max_rev,
            remaining_budget_seconds=remaining_budget_seconds,
            remaining_experiments=remaining_experiments,
        )

        revised_plan: ExperimentPlan | None = None
        changes: tuple[ProposedPlanChange, ...] = ()
        replacement: ReplacementGuidance | None = None
        routing = RevisionRoutingPath.NONE
        expected_note = "Expected improvement is an unmeasured hypothesis pending P4/M1 validation."

        if decision == RevisionDecisionType.REFINE:
            revised_plan, changes, refine_note = self._build_targeted_refinement(
                current_plan,
                diagnosis,
                outcome,
                dataset_profile=dataset_profile,
                task_assessment=task_assessment,
            )
            if revised_plan is not None:
                routing = RevisionRoutingPath.PATH_A_TARGETED_ADJUSTMENT
                rationale = f"{rationale} {refine_note}"
                expected_note = (
                    "Estimate: targeted adjustment aims to resolve "
                    f"{diagnosis.failure_class.value}; unmeasured until re-evaluated."
                )
            else:
                # Escalate to REPLACE if minimal targeted refinement is unavailable.
                decision = RevisionDecisionType.REPLACE
                rationale = f"{refine_note} Escalating to Path B strategy replacement."

        if decision == RevisionDecisionType.REPLACE:
            routing = RevisionRoutingPath.PATH_B_NEW_STRATEGY
            avoid_ests = tuple(
                sorted(
                    {
                        current_plan.model.estimator.component_id,
                        *(att.estimator_id for att in prior_attempts),
                    }
                )
            )
            replacement = ReplacementGuidance(
                constraints=PlanConstraints(
                    forbidden_estimators=avoid_ests,
                    preferred_metric=current_plan.evaluation.primary_metric,
                    prefer_lightweight=(
                        diagnosis.failure_class == FailureClass.RESOURCE_EXHAUSTION
                    ),
                ),
                avoid_model_families=(current_plan.model.model_family,),
                failure_summary=diagnosis.summary,
            )
            expected_note = (
                "Estimate: exploring a distinct strategy family via A2/A3 may improve outcome; "
                "not a guarantee."
            )

        return RevisionProposal(
            proposal_id=f"rev_{uuid.uuid4().hex[:12]}",
            policy_version=self._settings.a4_policy_version,
            run_id=outcome.run_id,
            correlation_id=outcome.correlation_id,
            original_candidate_id=outcome.candidate_id,
            original_plan_id=outcome.plan_id,
            original_experiment_id=outcome.experiment_id,
            revision_number=revision_number,
            decision=decision,
            routing_path=routing,
            diagnosis=diagnosis,
            proposed_changes=changes,
            revised_plan=revised_plan,
            replacement_guidance=replacement,
            rationale=rationale[:1000],
            expected_benefit_estimate=expected_note[:512],
            repeated_failure_detected=repeated,
            remaining_budget_seconds=max(0.0, remaining_budget_seconds),
            remaining_revisions_allowed=max(0, max_rev - revision_number),
            prior_attempts=tuple(prior_attempts),
            stop_reason=stop_reason,
        )
