"""A2.1 & A2.4 — Planning context assembly, strategy generation, and bounded correction."""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from agentic_automl.agents.errors import AgentError, AgentErrorCode, make_agent_error
from agentic_automl.agents.plan_schemas import (
    ExperienceAdvisoryRef,
    ExperimentPlan,
    PlanEvaluationStrategy,
    PlanFeatureStrategy,
    PlanGenerationHandoff,
    PlanGenerationRequest,
    PlanModelStrategy,
    PlanPreprocessingStrategy,
    PlanProvenance,
    PlanTuningIntent,
    PlanValidationReport,
    RejectedPlanRecord,
    TuningIntensity,
)
from agentic_automl.agents.plan_validation import PlanValidator, _datasets_match
from agentic_automl.agents.settings import AgentSettings
from agentic_automl.contracts import ErrorCategory, PrivacyDecisionStatus
from agentic_automl.contracts.metadata import unfreeze_value
from agentic_automl.data import (
    DatasetProfile,
    LogicalColumnType,
    NormalizedUserRequest,
    TaskType,
    TaskUnderstandingAssessment,
    require_planning_ready,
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
from agentic_automl.pipelines import (
    ColumnGroupSpec,
    ComponentRegistry,
    ComponentRole,
    EstimatorSpec,
    PipelineTaskType,
    StepSpec,
    get_default_registry,
)
from agentic_automl.privacy import DestinationKind, PrivacyAssessment, PrivacyController
from agentic_automl.training.metrics import get_metric_direction, resolve_primary_metric

_NUMERICAL_TYPES = frozenset({LogicalColumnType.INTEGER, LogicalColumnType.FLOAT})

_TASK_MAP = {
    TaskType.BINARY_CLASSIFICATION: PipelineTaskType.BINARY_CLASSIFICATION,
    TaskType.MULTICLASS_CLASSIFICATION: PipelineTaskType.MULTICLASS_CLASSIFICATION,
    TaskType.REGRESSION: PipelineTaskType.REGRESSION,
}

_MODEL_FAMILY_MAP = {
    "clf_logistic_regression": "linear",
    "clf_decision_tree": "tree",
    "clf_random_forest": "bagging_ensemble",
    "clf_extra_trees": "bagging_ensemble",
    "clf_knn": "neighbors",
    "clf_svc": "kernel_svm",
    "clf_hist_gradient_boosting": "gradient_boosting",
    "reg_linear_regression": "linear",
    "reg_ridge": "linear",
    "reg_lasso": "linear",
    "reg_decision_tree": "tree",
    "reg_random_forest": "bagging_ensemble",
    "reg_extra_trees": "bagging_ensemble",
    "reg_knn": "neighbors",
    "reg_svr": "kernel_svm",
    "reg_hist_gradient_boosting": "gradient_boosting",
}

_NEEDS_SCALING = frozenset(
    {
        "clf_logistic_regression",
        "clf_knn",
        "clf_svc",
        "reg_linear_regression",
        "reg_ridge",
        "reg_lasso",
        "reg_knn",
        "reg_svr",
    }
)

_STRATEGY_BATCH_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["strategies"],
    "properties": {
        "strategies": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "model_family",
                    "estimator_id",
                    "numerical_step_ids",
                    "categorical_step_ids",
                    "primary_metric",
                    "rationale",
                ],
                "properties": {
                    "model_family": {"type": "string"},
                    "estimator_id": {"type": "string"},
                    "estimator_params": {"type": "object"},
                    "numerical_step_ids": {"type": "array", "items": {"type": "string"}},
                    "categorical_step_ids": {"type": "array", "items": {"type": "string"}},
                    "feature_selector_id": {"type": ["string", "null"]},
                    "tuning_intensity": {
                        "type": "string",
                        "enum": ["none", "light", "moderate", "thorough"],
                    },
                    "suggested_max_trials": {"type": "integer"},
                    "primary_metric": {"type": "string"},
                    "metric_rationale": {"type": "string"},
                    "rationale": {"type": "string"},
                    "assumptions": {"type": "array", "items": {"type": "string"}},
                },
            },
        }
    },
    "additionalProperties": False,
}

_SINGLE_STRATEGY_JSON_SCHEMA: dict[str, Any] = _STRATEGY_BATCH_JSON_SCHEMA["properties"][
    "strategies"
]["items"]


@dataclass(frozen=True)
class PlanningContext:
    """A2.1 assembled authoritative planning context (no raw rows or protected mappings)."""

    user_request: NormalizedUserRequest
    dataset_profile: DatasetProfile
    task_assessment: TaskUnderstandingAssessment
    privacy_assessment: PrivacyAssessment
    experience_refs: tuple[ExperienceAdvisoryRef, ...] = ()

    def __post_init__(self) -> None:
        try:
            require_planning_ready(self.task_assessment)
        except Exception as exc:
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.BLOCKED_BY_D3,
                    f"Cannot assemble A2 PlanningContext: {exc}",
                    category=ErrorCategory.VALIDATION,
                )
            ) from exc

        req_ref = self.user_request.dataset_reference
        prof_ref = self.dataset_profile.dataset_reference
        task_ref = self.task_assessment.dataset_reference
        priv_ref = self.privacy_assessment.dataset_reference

        if not (
            _datasets_match(req_ref, prof_ref)
            and _datasets_match(req_ref, task_ref)
            and _datasets_match(req_ref, priv_ref)
        ):
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.MISSING_CONTEXT,
                    "Upstream dataset references do not match across D1/D2/D3/D4",
                    category=ErrorCategory.VALIDATION,
                )
            )
        if (
            not self.privacy_assessment.llm_context_release_authorized
            or self.privacy_assessment.sanitized_context is None
        ):
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.PRIVACY_VIOLATION,
                    "D4 privacy assessment must authorize sanitized context before A2 planning",
                    category=ErrorCategory.PRIVACY,
                )
            )


def _split_columns(profile: DatasetProfile) -> tuple[tuple[str, ...], tuple[str, ...]]:
    target = profile.confirmed_target_column
    num_cols: list[str] = []
    cat_cols: list[str] = []
    for col in profile.columns:
        if col.column_name == target:
            continue
        if col.logical_type in _NUMERICAL_TYPES:
            num_cols.append(col.column_name)
        else:
            cat_cols.append(col.column_name)
    return tuple(num_cols), tuple(cat_cols)


class ExperimentPlanner:
    """A2 generator creating, validating, and boundedly correcting ExperimentPlans."""

    def __init__(
        self,
        *,
        settings: AgentSettings | None = None,
        registry: ComponentRegistry | None = None,
        validator: PlanValidator | None = None,
        llm_provider: LLMProvider | None = None,
        privacy_controller: PrivacyController | None = None,
    ) -> None:
        self._settings = settings if settings is not None else AgentSettings()
        self._registry = registry if registry is not None else get_default_registry()
        self._validator = validator if validator is not None else PlanValidator(self._registry)
        self._llm = llm_provider
        self._privacy = privacy_controller

    def _check_privacy_and_prompt(
        self,
        context: PlanningContext,
        prompt_text: str,
    ) -> None:
        priv_ref = context.privacy_assessment.to_f3_decision_reference()
        if priv_ref.status not in {
            PrivacyDecisionStatus.APPROVED,
            PrivacyDecisionStatus.REDACTED_APPROVED,
        }:
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.PRIVACY_VIOLATION,
                    "D4 privacy decision is not approved for A2 LLM planning",
                    category=ErrorCategory.PRIVACY,
                )
            )
        if len(prompt_text) > self._settings.a2_prompt_max_chars:
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.GENERATION_FAILED,
                    "Assembled A2 prompt exceeds configured a2_prompt_max_chars",
                    category=ErrorCategory.RESOURCE,
                    details={"prompt_chars": len(prompt_text)},
                )
            )
        if self._privacy is not None:
            endpoint = (
                self._llm.settings.endpoint
                if self._llm is not None
                else "http://127.0.0.1:11434"
            )
            recheck = self._privacy.revalidate_candidate_payload(
                profile=context.dataset_profile,
                assessment=context.privacy_assessment,
                destination_kind=DestinationKind.LOCAL_LLM,
                endpoint=endpoint,
                candidate_text=prompt_text,
            )
            if not recheck.passed:
                raise AgentError(
                    make_agent_error(
                        AgentErrorCode.PRIVACY_VIOLATION,
                        "A2 prompt failed D4.5 revalidation before LLM dispatch",
                        category=ErrorCategory.PRIVACY,
                        details={"failure_reasons": list(recheck.failure_reasons)},
                    )
                )

    def _allowed_component_lists(
        self,
        request: PlanGenerationRequest,
        *,
        task_type: PipelineTaskType,
    ) -> tuple[list[str], list[str], list[str], list[str]]:
        allowed_estimators = [e.component_id for e in self._registry.list_estimators(task_type)]
        if request.constraints.allowed_estimators:
            allowed_estimators = [
                e for e in allowed_estimators if e in request.constraints.allowed_estimators
            ]
        if request.constraints.forbidden_estimators:
            allowed_estimators = [
                e
                for e in allowed_estimators
                if e not in request.constraints.forbidden_estimators
            ]

        num_steps = [
            c.component_id
            for c in self._registry.list_all()
            if c.role in {ComponentRole.NUMERICAL_IMPUTER, ComponentRole.SCALER}
        ]
        cat_steps = [
            c.component_id
            for c in self._registry.list_all()
            if c.role in {ComponentRole.CATEGORICAL_IMPUTER, ComponentRole.ENCODER}
        ]
        selectors = [
            c.component_id
            for c in self._registry.list_by_role(ComponentRole.FEATURE_SELECTOR)
        ]
        return allowed_estimators, num_steps, cat_steps, selectors

    def _build_llm_prompt(
        self,
        context: PlanningContext,
        request: PlanGenerationRequest,
        *,
        task_type: PipelineTaskType,
    ) -> tuple[str, str]:
        assert context.privacy_assessment.sanitized_context is not None
        allowed_estimators, num_steps, cat_steps, selectors = self._allowed_component_lists(
            request, task_type=task_type
        )
        num_cols, cat_cols = _split_columns(context.dataset_profile)

        sanitized_summary = context.privacy_assessment.sanitized_context.model_dump(mode="json")
        prompt_payload = {
            "task_type": task_type.value,
            "complexity": context.task_assessment.complexity.level.value,
            "uncertainty": context.task_assessment.uncertainty.level.value,
            "exploration_scope": (
                context.task_assessment.planning_guidance.exploration_scope.value
                if context.task_assessment.planning_guidance is not None
                else "balanced"
            ),
            "authorized_allowance": request.authorized_allowance,
            "prefer_lightweight": request.constraints.prefer_lightweight,
            "has_numerical_columns": bool(num_cols),
            "has_categorical_columns": bool(cat_cols),
            "existing_model_families": list(request.existing_model_families),
            "preferred_metric": (
                request.constraints.preferred_metric
                or context.user_request.metric_preference
            ),
            "allowed_estimators": allowed_estimators,
            "allowed_numerical_steps": num_steps,
            "allowed_categorical_steps": cat_steps,
            "allowed_feature_selectors": selectors,
            "advisory_experience": [
                ref.model_dump(mode="json") for ref in context.experience_refs
            ],
            "sanitized_dataset_context": sanitized_summary,
        }
        system_prompt = (
            "You are A2 Experiment Plan Generator for tabular AutoML. "
            "Propose up to authorized_allowance diverse, feasible ML experiment strategies "
            "using ONLY exact string IDs copied verbatim from allowed_estimators, "
            "allowed_numerical_steps, allowed_categorical_steps, and allowed_feature_selectors. "
            "Never invent placeholder names. "
            "When has_numerical_columns is true, include a numerical imputer "
            "(e.g., [\"num_imputer_median\", \"scaler_standard\"]) in numerical_step_ids. "
            "When has_categorical_columns is true, include a categorical imputer and encoder "
            "(e.g., [\"cat_imputer_most_frequent\", \"encoder_onehot\"]) in categorical_step_ids. "
            "Never output executable Python code or raw data. "
            "Keep rationales and assumptions concise (one short sentence each)."
        )
        user_prompt = (
            f"Objective summary: {context.user_request.objective_original}\n"
            f"Planning context JSON:\n{json.dumps(prompt_payload, separators=(',', ':'))}"
        )
        return system_prompt, user_prompt

    def _raw_strategy_to_plan(
        self,
        raw: dict[str, Any],
        *,
        context: PlanningContext,
        request: PlanGenerationRequest,
        task_type: PipelineTaskType,
        num_cols: tuple[str, ...],
        cat_cols: tuple[str, ...],
        plan_id: str,
        plan_version: int = 1,
        parent_plan_id: str | None = None,
        generation_source: str = "llm",
        generation_attempt: int = 1,
        correction_count: int = 0,
    ) -> ExperimentPlan:
        est_id = str(raw.get("estimator_id", "")).strip() or "clf_logistic_regression"
        est_params = raw.get("estimator_params")
        if not isinstance(est_params, dict):
            est_params = {}
        family = str(raw.get("model_family", "")).strip() or _MODEL_FAMILY_MAP.get(
            est_id, "tabular"
        )

        raw_num_ids = raw.get("numerical_step_ids") or []
        raw_cat_ids = raw.get("categorical_step_ids") or []
        num_steps = (
            tuple(StepSpec(component_id=str(cid)) for cid in raw_num_ids)
            if num_cols
            else ()
        )
        cat_steps = (
            tuple(
                StepSpec(
                    component_id=str(cid),
                    params={"sparse_output": False} if str(cid) == "encoder_onehot" else {},
                )
                for cid in raw_cat_ids
            )
            if cat_cols
            else ()
        )

        fs_raw = raw.get("feature_selector_id")
        fs_step = None
        if isinstance(fs_raw, str) and fs_raw.strip():
            fs_id = fs_raw.strip()
            fs_params: dict[str, Any] = {}
            if fs_id == "selector_select_k_best":
                score_func = (
                    "f_regression"
                    if task_type == PipelineTaskType.REGRESSION
                    else "f_classif"
                )
                fs_params = {
                    "k": max(1, min(5, len(num_cols) + len(cat_cols))),
                    "score_func": score_func,
                }
            fs_step = StepSpec(component_id=fs_id, params=fs_params)

        intensity_raw = str(raw.get("tuning_intensity", "light")).strip().lower()
        try:
            intensity = TuningIntensity(intensity_raw)
        except ValueError:
            intensity = TuningIntensity.LIGHT

        default_trials = 3 if request.constraints.prefer_lightweight else 5
        trials_raw = raw.get("suggested_max_trials", default_trials)
        trials = (
            int(trials_raw)
            if isinstance(trials_raw, int) and not isinstance(trials_raw, bool) and trials_raw >= 1
            else default_trials
        )
        if request.constraints.max_trials_per_candidate is not None:
            trials = min(trials, request.constraints.max_trials_per_candidate)
        if request.budget_reference is not None and request.budget_reference.max_trials is not None:
            trials = min(trials, request.budget_reference.max_trials)

        metric_raw = raw.get("primary_metric")
        primary_metric = (
            str(metric_raw).strip().lower()
            if isinstance(metric_raw, str) and metric_raw.strip()
            else resolve_primary_metric(
                request.constraints.preferred_metric or context.user_request.metric_preference,
                task_type,
                task_assessment=context.task_assessment,
            )
        )
        direction = get_metric_direction(primary_metric)

        val_protocol = (
            "kfold" if task_type == PipelineTaskType.REGRESSION else "stratified_kfold"
        )
        if context.dataset_profile.row_count < 15:
            val_protocol = (
                "holdout"
                if task_type == PipelineTaskType.REGRESSION
                else "stratified_holdout"
            )
        cv_folds = 3 if context.dataset_profile.row_count < 50 else 5

        assumptions_raw = raw.get("assumptions")
        assumptions = (
            tuple(str(a) for a in assumptions_raw if str(a).strip())
            if isinstance(assumptions_raw, list) and assumptions_raw
            else (
                f"Target '{context.dataset_profile.confirmed_target_column}' is aligned with D3.",
                "Preprocessing fits strictly within CV folds to prevent leakage.",
            )
        )
        rationale = str(raw.get("rationale", "")).strip() or (
            f"Dataset-grounded {family} strategy for {task_type.value}."
        )
        metric_rationale = str(raw.get("metric_rationale", "")).strip() or (
            f"Primary metric '{primary_metric}' matches {task_type.value} objective."
        )

        return ExperimentPlan(
            schema_version=self._settings.a2_plan_schema_version,
            plan_id=plan_id,
            plan_version=plan_version,
            parent_plan_id=parent_plan_id,
            run_id=request.run_id,
            task_id=request.task_id,
            request_id=request.request_id,
            correlation_id=request.correlation_id,
            objective_reference=context.user_request.objective_original[:1000],
            task_type=task_type,
            dataset_reference=context.dataset_profile.dataset_reference,
            target_column=context.dataset_profile.confirmed_target_column,
            columns=ColumnGroupSpec(numerical_columns=num_cols, categorical_columns=cat_cols),
            preprocessing=PlanPreprocessingStrategy(
                enabled=bool(num_steps or cat_steps),
                numerical_steps=num_steps,
                categorical_steps=cat_steps,
                rationale=(
                    f"Handle {len(num_cols)} numerical and {len(cat_cols)} categorical features "
                    "without leakage."
                ),
            ),
            feature_processing=PlanFeatureStrategy(
                feature_selection=fs_step,
                rationale=(
                    f"Apply {fs_step.component_id} post-transform."
                    if fs_step is not None
                    else "Retain all encoded features without univariate filtering."
                ),
            ),
            model=PlanModelStrategy(
                model_family=family,
                estimator=EstimatorSpec(component_id=est_id, params=est_params),
                rationale=rationale[:1000],
            ),
            tuning=PlanTuningIntent(
                enabled=intensity != TuningIntensity.NONE,
                intensity=intensity,
                suggested_max_trials=trials,
                sampler="tpe",
                rationale=f"Bounded {intensity.value} Optuna HPO within A1 trial limits.",
            ),
            evaluation=PlanEvaluationStrategy(
                primary_metric=primary_metric,
                direction=direction,
                validation_protocol=val_protocol,
                cv_folds=cv_folds,
                metric_rationale=metric_rationale[:1000],
            ),
            assumptions=assumptions,
            constraints=tuple(
                c
                for c in (
                    f"prefer_lightweight={request.constraints.prefer_lightweight}",
                    (
                        f"preferred_metric={request.constraints.preferred_metric}"
                        if request.constraints.preferred_metric
                        else ""
                    ),
                )
                if c
            ),
            rationale=rationale[:2000],
            provenance=PlanProvenance(
                profile_id=context.dataset_profile.profile_id,
                assessment_id=context.task_assessment.assessment_id,
                privacy_decision_id=context.privacy_assessment.decision_id,
                registry_version=self._registry.registry_version,
                generation_source=generation_source,
                generation_attempt=generation_attempt,
                correction_count=correction_count,
                experience_refs=context.experience_refs,
            ),
        )


    def _deterministic_strategy_dicts(
        self,
        context: PlanningContext,
        request: PlanGenerationRequest,
        *,
        task_type: PipelineTaskType,
        num_cols: tuple[str, ...],
        cat_cols: tuple[str, ...],
    ) -> list[dict[str, Any]]:
        metric = resolve_primary_metric(
            request.constraints.preferred_metric or context.user_request.metric_preference,
            task_type,
            task_assessment=context.task_assessment,
        )
        rows = context.dataset_profile.row_count
        is_imbalanced = bool(
            context.dataset_profile.target_profile is not None
            and context.dataset_profile.target_profile.is_imbalanced
        )
        has_missing = context.dataset_profile.missingness.total_missing_cells > 0
        total_feats = len(num_cols) + len(cat_cols)

        if task_type == PipelineTaskType.REGRESSION:
            candidates = [
                ("reg_ridge", "linear", TuningIntensity.LIGHT, {"alpha": 1.0}),
                (
                    "reg_random_forest",
                    "bagging_ensemble",
                    TuningIntensity.MODERATE,
                    {"n_estimators": 80},
                ),
                (
                    "reg_hist_gradient_boosting",
                    "gradient_boosting",
                    TuningIntensity.MODERATE,
                    {"max_iter": 80},
                ),
                (
                    "reg_extra_trees",
                    "bagging_ensemble",
                    TuningIntensity.LIGHT,
                    {"n_estimators": 80},
                ),
                ("reg_decision_tree", "tree", TuningIntensity.LIGHT, {"max_depth": 8}),
                ("reg_knn", "neighbors", TuningIntensity.LIGHT, {"n_neighbors": 5}),
            ]
        else:
            bal_params: dict[str, Any] = {"class_weight": "balanced"} if is_imbalanced else {}
            candidates = [
                (
                    "clf_logistic_regression",
                    "linear",
                    TuningIntensity.LIGHT,
                    {"max_iter": 1000, **bal_params},
                ),
                (
                    "clf_random_forest",
                    "bagging_ensemble",
                    TuningIntensity.MODERATE,
                    {"n_estimators": 80, **bal_params},
                ),
                (
                    "clf_hist_gradient_boosting",
                    "gradient_boosting",
                    TuningIntensity.MODERATE,
                    {"max_iter": 80},
                ),
                (
                    "clf_extra_trees",
                    "bagging_ensemble",
                    TuningIntensity.LIGHT,
                    {"n_estimators": 80, **bal_params},
                ),
                (
                    "clf_decision_tree",
                    "tree",
                    TuningIntensity.LIGHT,
                    {"max_depth": 8, **bal_params},
                ),
                ("clf_svc", "kernel_svm", TuningIntensity.LIGHT, {"probability": True}),
            ]

        if request.constraints.prefer_lightweight or rows > 25_000:
            candidates = [c for c in candidates if c[0] not in {"clf_svc", "reg_svr"}]

        if request.constraints.allowed_estimators:
            candidates = [c for c in candidates if c[0] in request.constraints.allowed_estimators]
        if request.constraints.forbidden_estimators:
            candidates = [
                c for c in candidates if c[0] not in request.constraints.forbidden_estimators
            ]

        # Lightly prioritize positively hinted estimators from advisory experience without
        # removing diverse unexplored families.
        if context.experience_refs:
            hinted_ests = {
                cand_id
                for cand_id, *_ in candidates
                for ref in context.experience_refs
                if "failure_caution" not in ref.note and cand_id in ref.note
            }
            if hinted_ests:
                candidates.sort(key=lambda item: (item[0] not in hinted_ests,))

        # On top-up requests, prioritize model families not already explored.
        if request.is_top_up and request.existing_model_families:
            seen_fams = set(request.existing_model_families)
            candidates.sort(key=lambda item: (item[1] in seen_fams,))

        strategies: list[dict[str, Any]] = []
        for idx, (est_id, family, intensity, est_params) in enumerate(
            candidates[: request.authorized_allowance]
        ):
            num_step_ids: list[str] = []
            if num_cols:
                imp_id = (
                    "num_imputer_median"
                    if has_missing or idx % 2 == 0
                    else "num_imputer_mean"
                )
                num_step_ids.append(imp_id)
                if est_id in _NEEDS_SCALING:
                    num_step_ids.append("scaler_robust" if idx % 2 == 1 else "scaler_standard")

            cat_step_ids: list[str] = []
            if cat_cols:
                cat_step_ids.extend(["cat_imputer_most_frequent", "encoder_onehot"])

            fs_id = (
                "selector_variance_threshold"
                if (total_feats >= 8 and idx % 3 == 2)
                else None
            )
            strategies.append(
                {
                    "model_family": family,
                    "estimator_id": est_id,
                    "estimator_params": est_params,
                    "numerical_step_ids": num_step_ids,
                    "categorical_step_ids": cat_step_ids,
                    "feature_selector_id": fs_id,
                    "tuning_intensity": intensity.value,
                    "suggested_max_trials": 5 if intensity == TuningIntensity.MODERATE else 3,
                    "primary_metric": metric,
                    "metric_rationale": (
                        f"Metric '{metric}' selected from D1/D3 guidance for {task_type.value}."
                    ),
                    "rationale": (
                        f"Dataset-grounded {family} ({est_id}) tailored to {rows} rows, "
                        f"{total_feats} features, "
                        f"complexity={context.task_assessment.complexity.level.value}."
                    ),
                    "assumptions": [
                        f"Dataset has {rows} rows and {total_feats} feature columns.",
                        "All transformations fit strictly inside CV folds.",
                    ],
                }
            )
        return strategies

    def _request_llm_correction(
        self,
        *,
        plan: ExperimentPlan,
        report: PlanValidationReport,
        context: PlanningContext,
        request: PlanGenerationRequest,
        task_type: PipelineTaskType,
        num_cols: tuple[str, ...],
        cat_cols: tuple[str, ...],
        attempt_idx: int,
    ) -> tuple[ExperimentPlan | None, int]:
        if self._llm is None:
            return None, 0

        issue_summary = [
            {
                "rule_code": issue.rule_code,
                "field_path": issue.field_path,
                "component_id": issue.component_id,
                "message": issue.message,
            }
            for issue in report.issues
        ]
        allowed_estimators, num_steps, cat_steps, _ = self._allowed_component_lists(
            request, task_type=task_type
        )
        sys_msg = (
            "Fix the invalid AutoML experiment strategy using ONLY exact IDs copied verbatim "
            "from the provided allowed lists and valid task metrics."
        )
        usr_msg = (
            f"Previous strategy failed validation with issues: {json.dumps(issue_summary)}\n"
            f"Allowed estimators: {allowed_estimators}\n"
            f"Allowed numerical steps: {num_steps}\n"
            f"Allowed categorical steps: {cat_steps}\n"
            f"Has numerical columns: {bool(num_cols)}; has categorical columns: {bool(cat_cols)}\n"
            f"Task type: {task_type.value}; metric: {plan.evaluation.primary_metric}\n"
            f"Original model_family={plan.model.model_family}, "
            f"estimator={plan.model.estimator.component_id}"
        )
        self._check_privacy_and_prompt(context, f"{sys_msg}\n{usr_msg}")
        llm_req = InferenceRequest(
            request_id=f"{request.request_id}_fix_{plan.plan_id}_{attempt_idx}",
            run_id=request.run_id,
            correlation_id=request.correlation_id,
            task_id=request.task_id,
            requester="A2.plan_corrector",
            messages=(
                LLMMessage(role=MessageRole.SYSTEM, content=sys_msg),
                LLMMessage(role=MessageRole.USER, content=usr_msg),
            ),
            response_format=StructuredOutputSpec(
                mode=ResponseFormatMode.JSON_SCHEMA,
                schema_name="a2.plan_correction",
                schema_version="1.0",
                json_schema=_SINGLE_STRATEGY_JSON_SCHEMA,
                allow_json_mode_fallback=True,
            ),
            budget=request.budget_reference,
            contains_dataset_context=True,
            privacy_decision=context.privacy_assessment.to_f3_decision_reference(),
        )
        resp = self._llm.infer(llm_req)
        tokens = resp.usage.total_tokens or 0
        if resp.status != InferenceStatus.SUCCEEDED or resp.parsed_json is None:
            return None, tokens
        corrected = self._raw_strategy_to_plan(
            dict(unfreeze_value(resp.parsed_json)),
            context=context,
            request=request,
            task_type=task_type,
            num_cols=num_cols,
            cat_cols=cat_cols,
            plan_id=f"{plan.plan_id}_v{plan.plan_version + 1}",
            plan_version=plan.plan_version + 1,
            parent_plan_id=plan.plan_id,
            generation_source="corrected",
            generation_attempt=plan.provenance.generation_attempt,
            correction_count=plan.provenance.correction_count + 1,
        )
        return corrected, tokens

    def validate_and_correct_plans(
        self,
        initial_plans: Sequence[ExperimentPlan],
        *,
        context: PlanningContext,
        request: PlanGenerationRequest,
    ) -> PlanGenerationHandoff:
        """Deterministically validate candidate plans and apply bounded LLM correction (A2.4)."""
        if len(initial_plans) > request.authorized_allowance:
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.ALLOWANCE_EXCEEDED,
                    f"Received {len(initial_plans)} plans exceeding A1 allowance "
                    f"{request.authorized_allowance}",
                    category=ErrorCategory.VALIDATION,
                    run_id=request.run_id,
                    correlation_id=request.correlation_id,
                )
            )
        task_type = _TASK_MAP[context.task_assessment.task_interpretation.task_type]
        num_cols, cat_cols = _split_columns(context.dataset_profile)

        valid_plans: list[ExperimentPlan] = []
        rejected_plans: list[RejectedPlanRecord] = []
        reports: list[PlanValidationReport] = []
        llm_calls_used = 0
        tokens_used = 0

        for plan in initial_plans:
            current = plan
            history: list[PlanValidationReport] = []
            report = self._validator.validate(
                current,
                dataset_profile=context.dataset_profile,
                task_assessment=context.task_assessment,
                constraints=request.constraints,
                budget_reference=request.budget_reference,
            )
            history.append(report)
            reports.append(report)

            attempts = 0
            while (
                not report.valid
                and report.correctable
                and attempts < self._settings.a2_max_correction_attempts
                and self._llm is not None
            ):
                attempts += 1
                llm_calls_used += 1
                corrected, call_tokens = self._request_llm_correction(
                    plan=current,
                    report=report,
                    context=context,
                    request=request,
                    task_type=task_type,
                    num_cols=num_cols,
                    cat_cols=cat_cols,
                    attempt_idx=attempts,
                )
                tokens_used += call_tokens
                if corrected is None:
                    break
                current = corrected
                report = self._validator.validate(
                    current,
                    dataset_profile=context.dataset_profile,
                    task_assessment=context.task_assessment,
                    constraints=request.constraints,
                    budget_reference=request.budget_reference,
                )
                history.append(report)
                reports.append(report)

            if report.valid:
                valid_plans.append(current)
            else:
                reason_code = (
                    AgentErrorCode.CORRECTION_EXHAUSTED
                    if attempts > 0
                    else AgentErrorCode.INVALID_PLAN
                )
                summary = "; ".join(i.message for i in report.issues)[:512] or "Plan invalid"
                rejected_plans.append(
                    RejectedPlanRecord(
                        plan_id=current.plan_id,
                        plan_version=current.plan_version,
                        parent_plan_id=current.parent_plan_id,
                        attempts_made=1 + attempts,
                        correctable=report.correctable,
                        issues=report.issues,
                        validation_history=tuple(history),
                        reason=summary,
                        error=make_agent_error(
                            reason_code,
                            summary,
                            category=ErrorCategory.VALIDATION,
                            run_id=request.run_id,
                            correlation_id=request.correlation_id,
                            details={
                                "plan_id": current.plan_id,
                                "attempts_made": 1 + attempts,
                            },
                        ),
                    )
                )

        return PlanGenerationHandoff(
            run_id=request.run_id,
            correlation_id=request.correlation_id,
            request_id=request.request_id,
            a1_approval_id=request.a1_approval_id,
            authorized_allowance=request.authorized_allowance,
            valid_plans=tuple(valid_plans),
            rejected_plans=tuple(rejected_plans),
            validation_reports=tuple(reports),
            llm_calls_used=llm_calls_used,
            tokens_used=tokens_used,
        )

    def generate_plans(
        self,
        context: PlanningContext,
        request: PlanGenerationRequest,
    ) -> PlanGenerationHandoff:
        """Generate, deterministically validate, and boundedly correct plans within A1 allowance."""
        if request.authorized_allowance > self._settings.a2_max_plans_per_request:
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.ALLOWANCE_EXCEEDED,
                    f"authorized_allowance={request.authorized_allowance} exceeds A2 cap "
                    f"{self._settings.a2_max_plans_per_request}",
                    category=ErrorCategory.VALIDATION,
                    run_id=request.run_id,
                    correlation_id=request.correlation_id,
                )
            )

        task_type = _TASK_MAP.get(context.task_assessment.task_interpretation.task_type)
        if task_type is None:
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.BLOCKED_BY_D3,
                    "Unsupported task type for A2 experiment plan generation",
                    category=ErrorCategory.VALIDATION,
                    run_id=request.run_id,
                    correlation_id=request.correlation_id,
                )
            )

        num_cols, cat_cols = _split_columns(context.dataset_profile)
        llm_calls_used = 0
        tokens_used = 0
        raw_strategies: list[dict[str, Any]]
        gen_source = "deterministic"

        if self._llm is not None:
            sys_prompt, usr_prompt = self._build_llm_prompt(
                context, request, task_type=task_type
            )
            self._check_privacy_and_prompt(context, f"{sys_prompt}\n{usr_prompt}")
            llm_req = InferenceRequest(
                request_id=f"{request.request_id}_gen",
                run_id=request.run_id,
                correlation_id=request.correlation_id,
                task_id=request.task_id,
                requester="A2.plan_generator",
                messages=(
                    LLMMessage(role=MessageRole.SYSTEM, content=sys_prompt),
                    LLMMessage(role=MessageRole.USER, content=usr_prompt),
                ),
                response_format=StructuredOutputSpec(
                    mode=ResponseFormatMode.JSON_SCHEMA,
                    schema_name="a2.strategy_batch",
                    schema_version="1.0",
                    json_schema=_STRATEGY_BATCH_JSON_SCHEMA,
                    allow_json_mode_fallback=True,
                ),
                budget=request.budget_reference,
                contains_dataset_context=True,
                privacy_decision=context.privacy_assessment.to_f3_decision_reference(),
            )
            resp = self._llm.infer(llm_req)
            llm_calls_used += 1
            tokens_used += resp.usage.total_tokens or 0
            if resp.status != InferenceStatus.SUCCEEDED or resp.parsed_json is None:
                raise AgentError(
                    make_agent_error(
                        AgentErrorCode.GENERATION_FAILED,
                        (
                            resp.error.message
                            if resp.error is not None
                            else "F2 LLM strategy generation failed"
                        ),
                        category=ErrorCategory.PROVIDER,
                        retryable=bool(resp.error.retryable) if resp.error else False,
                        run_id=request.run_id,
                        correlation_id=request.correlation_id,
                        cause=resp.error,
                    )
                )
            unfrozen_payload = unfreeze_value(resp.parsed_json)
            strategies_obj = (
                unfrozen_payload.get("strategies")
                if isinstance(unfrozen_payload, dict)
                else None
            )
            if not isinstance(strategies_obj, list):
                raise AgentError(
                    make_agent_error(
                        AgentErrorCode.INVALID_PLAN,
                        "LLM strategy response did not return a 'strategies' list",
                        category=ErrorCategory.VALIDATION,
                        run_id=request.run_id,
                        correlation_id=request.correlation_id,
                    )
                )
            raw_strategies = [
                dict(item)
                for item in strategies_obj[: request.authorized_allowance]
                if isinstance(item, dict)
            ]
            gen_source = "llm"
        else:
            raw_strategies = self._deterministic_strategy_dicts(
                context,
                request,
                task_type=task_type,
                num_cols=num_cols,
                cat_cols=cat_cols,
            )

        batch_prefix = uuid.uuid4().hex[:6]
        initial_plans = [
            self._raw_strategy_to_plan(
                raw,
                context=context,
                request=request,
                task_type=task_type,
                num_cols=num_cols,
                cat_cols=cat_cols,
                plan_id=f"plan_{batch_prefix}_{idx + 1:02d}",
                generation_source=gen_source,
            )
            for idx, raw in enumerate(raw_strategies[: request.authorized_allowance])
        ]

        handoff = self.validate_and_correct_plans(
            initial_plans,
            context=context,
            request=request,
        )
        return handoff.model_copy(
            update={
                "llm_calls_used": handoff.llm_calls_used + llm_calls_used,
                "tokens_used": handoff.tokens_used + tokens_used,
            }
        )
