"""A2.3 — Deterministic plan compatibility, P1 capability, and constraint validator."""

from __future__ import annotations

from agentic_automl.agents.plan_schemas import (
    SUPPORTED_PLAN_SCHEMA_VERSIONS,
    ExperimentPlan,
    PlanConstraints,
    PlanValidationIssue,
    PlanValidationReport,
)
from agentic_automl.contracts import BudgetReference, DatasetReference
from agentic_automl.data import (
    DatasetProfile,
    LogicalColumnType,
    PlanningReadiness,
    TaskType,
    TaskUnderstandingAssessment,
)
from agentic_automl.pipelines import (
    ComponentRegistry,
    ComponentRole,
    PipelineTaskType,
    get_default_registry,
    validate_pipeline_specification,
)
from agentic_automl.training.metrics import (
    CLASSIFICATION_METRICS,
    REGRESSION_METRICS,
    get_metric_direction,
)

_TASK_MAP = {
    TaskType.BINARY_CLASSIFICATION: PipelineTaskType.BINARY_CLASSIFICATION,
    TaskType.MULTICLASS_CLASSIFICATION: PipelineTaskType.MULTICLASS_CLASSIFICATION,
    TaskType.REGRESSION: PipelineTaskType.REGRESSION,
}
_CLASSIFICATION_SCORE_FUNCS = frozenset({"f_classif", "mutual_info_classif"})
_REGRESSION_SCORE_FUNCS = frozenset({"f_regression", "mutual_info_regression"})


def _datasets_match(a: DatasetReference, b: DatasetReference) -> bool:
    return (
        a.dataset_id == b.dataset_id
        and a.dataset_version == b.dataset_version
        and a.fingerprint_sha256 == b.fingerprint_sha256
    )


class PlanValidator:
    """Deterministic A2.3 validator (LLM self-assessment never substitutes for these checks)."""

    def __init__(self, registry: ComponentRegistry | None = None) -> None:
        self._registry = registry if registry is not None else get_default_registry()

    def validate(
        self,
        plan: ExperimentPlan,
        *,
        dataset_profile: DatasetProfile,
        task_assessment: TaskUnderstandingAssessment,
        constraints: PlanConstraints | None = None,
        budget_reference: BudgetReference | None = None,
    ) -> PlanValidationReport:
        """Deterministically validate schema, D3/D2 alignment, P1 compatibility & constraints."""
        issues: list[PlanValidationIssue] = []
        warnings: list[str] = []

        # 1. Schema version & D3 planning-readiness gate.
        if plan.schema_version not in SUPPORTED_PLAN_SCHEMA_VERSIONS:
            issues.append(
                PlanValidationIssue(
                    rule_code="A2.UNSUPPORTED_SCHEMA_VERSION",
                    field_path="schema_version",
                    correctable=False,
                    message=f"Unsupported schema_version '{plan.schema_version}'",
                )
            )

        if (
            task_assessment.planning_readiness == PlanningReadiness.BLOCKED
            or not task_assessment.is_planning_ready
        ):
            issues.append(
                PlanValidationIssue(
                    rule_code="A2.D3_PLANNING_BLOCKED",
                    field_path="task_assessment",
                    correctable=False,
                    message="D3 planning_readiness is BLOCKED; planning is prohibited",
                )
            )

        # 2. Dataset & target alignment (fatal if mismatched).
        if not _datasets_match(plan.dataset_reference, dataset_profile.dataset_reference):
            issues.append(
                PlanValidationIssue(
                    rule_code="A2.DATASET_MISMATCH",
                    field_path="dataset_reference",
                    correctable=False,
                    message="Plan dataset_reference does not match DatasetProfile",
                )
            )
        if not _datasets_match(plan.dataset_reference, task_assessment.dataset_reference):
            issues.append(
                PlanValidationIssue(
                    rule_code="A2.ASSESSMENT_DATASET_MISMATCH",
                    field_path="dataset_reference",
                    correctable=False,
                    message="Plan dataset_reference does not match TaskUnderstandingAssessment",
                )
            )

        expected_target = task_assessment.target_suitability.target_column
        if plan.target_column != expected_target:
            issues.append(
                PlanValidationIssue(
                    rule_code="A2.TARGET_MISMATCH",
                    field_path="target_column",
                    correctable=False,
                    message=(
                        f"Plan target_column '{plan.target_column}' does not match D3-confirmed "
                        f"target '{expected_target}'"
                    ),
                )
            )

        expected_task = _TASK_MAP.get(task_assessment.task_interpretation.task_type)
        if expected_task is None:
            issues.append(
                PlanValidationIssue(
                    rule_code="A2.UNSUPPORTED_TASK_TYPE",
                    field_path="task_type",
                    correctable=False,
                    message=(
                        "D3 task type "
                        f"'{task_assessment.task_interpretation.task_type.value}' is not "
                        "supported for supervised modeling"
                    ),
                )
            )
        elif plan.task_type != expected_task:
            issues.append(
                PlanValidationIssue(
                    rule_code="A2.TASK_TYPE_MISMATCH",
                    field_path="task_type",
                    correctable=True,
                    message=(
                        f"Plan task_type '{plan.task_type.value}' conflicts with D3 task "
                        f"'{expected_task.value}'"
                    ),
                )
            )

        # 3. Feature column existence and missingness profile checks.
        profile_cols = {col.column_name: col for col in dataset_profile.columns}
        missing_by_col = {
            col.column_name: col.missing_count for col in dataset_profile.missingness.columns
        }
        for col in plan.columns.numerical_columns:
            if col not in profile_cols:
                issues.append(
                    PlanValidationIssue(
                        rule_code="A2.UNKNOWN_NUMERICAL_COLUMN",
                        field_path="columns.numerical_columns",
                        correctable=False,
                        message=f"Numerical column '{col}' not found in DatasetProfile",
                    )
                )
        for col in plan.columns.categorical_columns:
            if col not in profile_cols:
                issues.append(
                    PlanValidationIssue(
                        rule_code="A2.UNKNOWN_CATEGORICAL_COLUMN",
                        field_path="columns.categorical_columns",
                        correctable=False,
                        message=f"Categorical column '{col}' not found in DatasetProfile",
                    )
                )

        # Check all non-target dataset columns are accounted for (no silent omissions).
        expected_features = {
            c.column_name for c in dataset_profile.columns if c.column_name != expected_target
        }
        assigned_features = set(plan.columns.numerical_columns) | set(
            plan.columns.categorical_columns
        )
        unassigned = sorted(expected_features - assigned_features)
        if unassigned:
            issues.append(
                PlanValidationIssue(
                    rule_code="A2.UNASSIGNED_FEATURE_COLUMNS",
                    field_path="columns",
                    correctable=True,
                    message=f"Plan omits dataset feature columns: {unassigned}",
                )
            )

        # 4. P1 component allowlist, role, and task-type validation.
        est_id = plan.model.estimator.component_id
        est_meta = None
        if not self._registry.has(est_id):
            issues.append(
                PlanValidationIssue(
                    rule_code="A2.UNSUPPORTED_ESTIMATOR",
                    field_path="model.estimator.component_id",
                    component_id=est_id,
                    correctable=True,
                    message=f"Estimator '{est_id}' is not in P1 allowlisted registry",
                )
            )
        else:
            est_meta = self._registry.get(est_id)
            if est_meta.role != ComponentRole.ESTIMATOR:
                issues.append(
                    PlanValidationIssue(
                        rule_code="A2.INVALID_ESTIMATOR_ROLE",
                        field_path="model.estimator.component_id",
                        component_id=est_id,
                        correctable=True,
                        message=f"Component '{est_id}' is not an estimator",
                    )
                )
            elif plan.task_type not in est_meta.supported_tasks:
                issues.append(
                    PlanValidationIssue(
                        rule_code="A2.ESTIMATOR_TASK_INCOMPATIBLE",
                        field_path="model.estimator.component_id",
                        component_id=est_id,
                        correctable=True,
                        message=(
                            f"Estimator '{est_id}' does not support task '{plan.task_type.value}'"
                        ),
                    )
                )

        # Check numerical/categorical/feature-selection components & cross-component rules.
        num_steps = plan.preprocessing.numerical_steps
        cat_steps = plan.preprocessing.categorical_steps
        has_num_imputer = False
        has_cat_imputer = False
        has_cat_encoder = False

        for idx, step in enumerate(num_steps):
            if not self._registry.has(step.component_id):
                issues.append(
                    PlanValidationIssue(
                        rule_code="A2.UNSUPPORTED_PREPROCESSING_COMPONENT",
                        field_path=f"preprocessing.numerical_steps[{idx}]",
                        component_id=step.component_id,
                        correctable=True,
                        message=f"Unknown numerical step '{step.component_id}'",
                    )
                )
                continue
            meta = self._registry.get(step.component_id)
            if meta.role == ComponentRole.NUMERICAL_IMPUTER:
                has_num_imputer = True

        for idx, step in enumerate(cat_steps):
            if not self._registry.has(step.component_id):
                issues.append(
                    PlanValidationIssue(
                        rule_code="A2.UNSUPPORTED_PREPROCESSING_COMPONENT",
                        field_path=f"preprocessing.categorical_steps[{idx}]",
                        component_id=step.component_id,
                        correctable=True,
                        message=f"Unknown categorical step '{step.component_id}'",
                    )
                )
                continue
            meta = self._registry.get(step.component_id)
            if meta.role == ComponentRole.CATEGORICAL_IMPUTER:
                has_cat_imputer = True
            if meta.role == ComponentRole.ENCODER:
                has_cat_encoder = True
                if step.component_id == "encoder_ordinal" and not step.params.get("categories"):
                    issues.append(
                        PlanValidationIssue(
                            rule_code="A2.ORDINAL_CATEGORIES_REQUIRED",
                            field_path=f"preprocessing.categorical_steps[{idx}].params",
                            component_id=step.component_id,
                            correctable=True,
                            message="encoder_ordinal requires explicit 'categories' list",
                        )
                    )

        if plan.columns.categorical_columns and not has_cat_encoder:
            issues.append(
                PlanValidationIssue(
                    rule_code="A2.MISSING_CATEGORICAL_ENCODER",
                    field_path="preprocessing.categorical_steps",
                    correctable=True,
                    message=(
                        "Categorical columns are present; an allowlisted encoder "
                        "(e.g., encoder_onehot) is required"
                    ),
                )
            )

        num_has_missing = any(
            missing_by_col.get(c, 0) > 0 for c in plan.columns.numerical_columns
        )
        cat_has_missing = any(
            missing_by_col.get(c, 0) > 0 for c in plan.columns.categorical_columns
        )
        if (
            plan.columns.numerical_columns
            and not has_num_imputer
            and (num_has_missing or (est_meta is not None and est_meta.requires_no_missing))
        ):
            issues.append(
                PlanValidationIssue(
                    rule_code="A2.MISSING_NUMERICAL_IMPUTER",
                    field_path="preprocessing.numerical_steps",
                    correctable=True,
                    message=(
                        "Numerical columns require a numerical imputer for missingness or "
                        "estimator compatibility"
                    ),
                )
            )
        if plan.columns.categorical_columns and not has_cat_imputer and cat_has_missing:
            issues.append(
                PlanValidationIssue(
                    rule_code="A2.MISSING_CATEGORICAL_IMPUTER",
                    field_path="preprocessing.categorical_steps",
                    correctable=True,
                    message="Categorical columns with missing values require a categorical imputer",
                )
            )

        if plan.feature_processing.feature_selection is not None:
            fs = plan.feature_processing.feature_selection
            if not self._registry.has(fs.component_id):
                issues.append(
                    PlanValidationIssue(
                        rule_code="A2.UNSUPPORTED_FEATURE_SELECTOR",
                        field_path="feature_processing.feature_selection",
                        component_id=fs.component_id,
                        correctable=True,
                        message=f"Unknown feature selector '{fs.component_id}'",
                    )
                )
            elif fs.component_id == "selector_select_k_best":
                score_func = str(fs.params.get("score_func", "f_classif"))
                if (
                    plan.task_type == PipelineTaskType.REGRESSION
                    and score_func not in _REGRESSION_SCORE_FUNCS
                ) or (
                    plan.task_type != PipelineTaskType.REGRESSION
                    and score_func not in _CLASSIFICATION_SCORE_FUNCS
                ):
                    issues.append(
                        PlanValidationIssue(
                            rule_code="A2.SELECTOR_SCORE_FUNC_MISMATCH",
                            field_path="feature_processing.feature_selection.params.score_func",
                            component_id=fs.component_id,
                            correctable=True,
                            message=(
                                f"score_func '{score_func}' is incompatible with task "
                                f"'{plan.task_type.value}'"
                            ),
                        )
                    )
                k_val = fs.params.get("k")
                if (
                    isinstance(k_val, int)
                    and not plan.columns.categorical_columns
                    and k_val > len(plan.columns.numerical_columns)
                ):
                    issues.append(
                        PlanValidationIssue(
                            rule_code="A2.SELECTOR_K_EXCEEDS_FEATURES",
                            field_path="feature_processing.feature_selection.params.k",
                            component_id=fs.component_id,
                            correctable=True,
                            message=(
                                f"SelectKBest k={k_val} exceeds available feature count "
                                f"{len(plan.columns.numerical_columns)}"
                            ),
                        )
                    )

        # 5. Delegate full P1 specification compatibility check when all components exist.
        if not issues:
            spec = plan.to_pipeline_specification(candidate_id="cand_a2_validate")
            p1_result = validate_pipeline_specification(
                spec,
                dataset_profile=dataset_profile,
                task_assessment=task_assessment,
                registry=self._registry,
            )
            if not p1_result.valid:
                for finding in p1_result.findings:
                    issues.append(
                        PlanValidationIssue(
                            rule_code=f"A2.P1.{finding.code}",
                            field_path=finding.field_path,
                            component_id=finding.component_id,
                            correctable=True,
                            message=finding.message,
                        )
                    )

        # 6. Metric & evaluation completeness.
        metric = plan.evaluation.primary_metric.strip().lower()
        allowed_metrics = (
            REGRESSION_METRICS
            if plan.task_type == PipelineTaskType.REGRESSION
            else CLASSIFICATION_METRICS
        )
        if metric not in allowed_metrics:
            issues.append(
                PlanValidationIssue(
                    rule_code="A2.INCOMPATIBLE_PRIMARY_METRIC",
                    field_path="evaluation.primary_metric",
                    correctable=True,
                    message=(
                        f"Primary metric '{metric}' is incompatible with task "
                        f"'{plan.task_type.value}'"
                    ),
                )
            )
        elif plan.evaluation.direction != get_metric_direction(metric):
            issues.append(
                PlanValidationIssue(
                    rule_code="A2.METRIC_DIRECTION_MISMATCH",
                    field_path="evaluation.direction",
                    correctable=True,
                    message=(
                        f"Metric '{metric}' requires direction "
                        f"'{get_metric_direction(metric).value}'"
                    ),
                )
            )

        # 7. User & resource constraints.
        if constraints is not None:
            if constraints.allowed_estimators and est_id not in constraints.allowed_estimators:
                issues.append(
                    PlanValidationIssue(
                        rule_code="A2.ESTIMATOR_NOT_ALLOWED",
                        field_path="model.estimator.component_id",
                        component_id=est_id,
                        correctable=True,
                        message=f"Estimator '{est_id}' violates allowed_estimators constraint",
                    )
                )
            if est_id in constraints.forbidden_estimators:
                issues.append(
                    PlanValidationIssue(
                        rule_code="A2.ESTIMATOR_FORBIDDEN",
                        field_path="model.estimator.component_id",
                        component_id=est_id,
                        correctable=True,
                        message=f"Estimator '{est_id}' is excluded by constraints",
                    )
                )
            if (
                constraints.preferred_metric is not None
                and metric != constraints.preferred_metric.strip().lower()
            ):
                issues.append(
                    PlanValidationIssue(
                        rule_code="A2.METRIC_PREFERENCE_MISMATCH",
                        field_path="evaluation.primary_metric",
                        correctable=True,
                        message=(
                            f"Primary metric '{metric}' violates user preference "
                            f"'{constraints.preferred_metric}'"
                        ),
                    )
                )
            if (
                constraints.max_trials_per_candidate is not None
                and plan.tuning.suggested_max_trials > constraints.max_trials_per_candidate
            ):
                issues.append(
                    PlanValidationIssue(
                        rule_code="A2.TRIAL_CONSTRAINT_EXCEEDED",
                        field_path="tuning.suggested_max_trials",
                        correctable=True,
                        message=(
                            f"suggested_max_trials={plan.tuning.suggested_max_trials} exceeds "
                            f"constraint {constraints.max_trials_per_candidate}"
                        ),
                    )
                )

        if (
            budget_reference is not None
            and budget_reference.max_trials is not None
            and plan.tuning.suggested_max_trials > budget_reference.max_trials
        ):
            issues.append(
                PlanValidationIssue(
                    rule_code="A2.BUDGET_TRIALS_EXCEEDED",
                    field_path="tuning.suggested_max_trials",
                    correctable=True,
                    message=(
                        f"suggested_max_trials={plan.tuning.suggested_max_trials} exceeds "
                        f"A1 budget max_trials={budget_reference.max_trials}"
                    ),
                )
            )

        # Check dense-matrix estimators with high-cardinality onehot warning.
        if (
            est_meta is not None
            and est_meta.requires_dense_input
            and any(
                profile_cols.get(c) is not None
                and profile_cols[c].logical_type != LogicalColumnType.EMPTY
                and profile_cols[c].is_high_cardinality
                for c in plan.columns.categorical_columns
            )
        ):
            warnings.append(
                f"Estimator '{est_id}' requires dense input alongside high-cardinality categoricals"
            )

        valid = len(issues) == 0
        correctable = (not valid) and all(issue.correctable for issue in issues)
        return PlanValidationReport(
            plan_id=plan.plan_id,
            plan_version=plan.plan_version,
            valid=valid,
            correctable=correctable,
            issues=tuple(issues),
            warnings=tuple(warnings),
        )
