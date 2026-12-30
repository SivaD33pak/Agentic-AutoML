"""Deterministic-first D3 Task Understanding, Complexity & Readiness Gate (XIV-22, XIV-34–38)."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Mapping
from typing import Any

from agentic_automl.contracts import (
    BudgetReference,
    DatasetReference,
    ErrorCategory,
    PrivacyDecisionReference,
    PrivacyDecisionStatus,
    RunId,
    TaskId,
    utc_now,
)
from agentic_automl.data.profile_schemas import (
    AccuracyLabel,
    DatasetProfile,
    LogicalColumnType,
    ProfileWarningCode,
    ProfilingStatus,
)
from agentic_automl.data.requests import detect_objective_task_hint
from agentic_automl.data.schemas import (
    DataError,
    DecisionSource,
    NormalizedUserRequest,
    SupportedTaskHint,
)
from agentic_automl.data.task_schemas import (
    ComplexityAssessment,
    ComplexityLevel,
    D3TaskSettings,
    DifficultyIndicator,
    DownstreamPlanningGuidance,
    ExplorationScope,
    PlanningReadiness,
    SanitizedObjectiveClarifier,
    TargetSuitabilityReport,
    TargetSuitabilityStatus,
    TaskErrorCode,
    TaskInterpretation,
    TaskType,
    TaskUnderstandingAssessment,
    UncertaintyAssessment,
    UncertaintyLevel,
    make_task_error,
)

_TASK_LOGGER = logging.getLogger("agentic_automl.data.task_analysis")


def _new_assessment_id() -> str:
    return f"d3_{uuid.uuid4().hex[:12]}"


class TaskAnalyzer:
    """Deterministic-first D3 task interpreter, suitability checker, and readiness gate."""

    def __init__(self, settings: D3TaskSettings | None = None) -> None:
        self._settings = settings if settings is not None else D3TaskSettings()

    @property
    def settings(self) -> D3TaskSettings:
        return self._settings

    def assess(
        self,
        request: NormalizedUserRequest,
        profile: DatasetProfile,
        *,
        run_id: RunId | None = None,
        task_id: TaskId | None = None,
        resource_budget: BudgetReference | None = None,
        clarifier: SanitizedObjectiveClarifier | None = None,
        sanitized_context: Mapping[str, Any] | None = None,
        privacy_decision: PrivacyDecisionReference | None = None,
        previous_assessment: TaskUnderstandingAssessment | None = None,
    ) -> TaskUnderstandingAssessment:
        """Assess task type, target suitability, complexity, uncertainty, and readiness."""
        req_ref = request.dataset_reference
        prof_ref = profile.dataset_reference

        if (
            req_ref.dataset_id != prof_ref.dataset_id
            or req_ref.dataset_version != prof_ref.dataset_version
            or (
                req_ref.fingerprint_sha256 is not None
                and prof_ref.fingerprint_sha256 is not None
                and req_ref.fingerprint_sha256 != prof_ref.fingerprint_sha256
            )
        ):
            raise DataError(
                make_task_error(
                    TaskErrorCode.DATASET_VERSION_MISMATCH,
                    "D1 request and D2 profile refer to different dataset versions",
                    category=ErrorCategory.VALIDATION,
                    details={
                        "request_dataset": f"{req_ref.dataset_id}:{req_ref.dataset_version}",
                        "profile_dataset": f"{prof_ref.dataset_id}:{prof_ref.dataset_version}",
                    },
                )
            )

        if request.target_column != profile.confirmed_target_column:
            raise DataError(
                make_task_error(
                    TaskErrorCode.TARGET_MISMATCH,
                    "D1 confirmed target column does not match D2 target_profile column",
                    category=ErrorCategory.VALIDATION,
                    details={
                        "request_target": request.target_column,
                        "profile_target": profile.confirmed_target_column,
                    },
                )
            )

        # D3.1 Task-type interpretation (deterministic first, optional D4-gated LLM clarifier).
        interpretation = self._interpret_task_type(
            request=request,
            profile=profile,
            clarifier=clarifier,
            sanitized_context=sanitized_context,
            privacy_decision=privacy_decision,
        )

        # D3.2 Target suitability assessment.
        suitability = self._assess_target_suitability(
            request=request,
            profile=profile,
            interpretation=interpretation,
        )

        # D3.3 Dataset/task difficulty indicators & deterministic complexity classification.
        complexity = self._assess_complexity(
            profile=profile,
            interpretation=interpretation,
            suitability=suitability,
            resource_budget=resource_budget,
        )

        # D3.4 Distinct planning uncertainty assessment.
        uncertainty = self._assess_uncertainty(
            profile=profile,
            interpretation=interpretation,
            suitability=suitability,
        )

        # D3.5 Strict blocking policy and downstream guidance.
        block_reasons: list[str] = []
        required_actions: list[str] = []
        all_warnings: list[str] = []

        if interpretation.task_type in {
            TaskType.UNSUPPORTED,
            TaskType.AMBIGUOUS,
            TaskType.UNRESOLVED,
        }:
            block_reasons.extend(interpretation.conflicts or interpretation.evidence)
            if interpretation.task_type == TaskType.UNSUPPORTED:
                required_actions.append(
                    "Provide a supervised classification or regression objective."
                )
            else:
                required_actions.append(
                    "Clarify whether the task is supervised classification or regression."
                )

        if suitability.status in {
            TargetSuitabilityStatus.UNSUITABLE,
            TargetSuitabilityStatus.REQUIRES_CLARIFICATION,
        }:
            block_reasons.extend(suitability.blocking_issues)
            if suitability.status == TargetSuitabilityStatus.UNSUITABLE:
                required_actions.append(
                    "Select a different target column or supply a valid dataset version."
                )
            else:
                required_actions.append(
                    "Confirm target column and intended task type (classification vs regression)."
                )

        all_warnings.extend(suitability.warnings)
        for pw in profile.warnings:
            if pw.code in {
                ProfileWarningCode.INCOMPLETE_CHECK,
                ProfileWarningCode.POTENTIAL_LEAKAGE,
                ProfileWarningCode.DUPLICATE_COLUMN_NAMES,
            }:
                all_warnings.append(pw.message)

        dedup_blocks = tuple(dict.fromkeys(block_reasons))
        dedup_actions = tuple(dict.fromkeys(required_actions))
        dedup_warnings = tuple(dict.fromkeys(all_warnings))

        if dedup_blocks:
            readiness = PlanningReadiness.BLOCKED
            is_ready = False
            guidance: DownstreamPlanningGuidance | None = None
        else:
            readiness = (
                PlanningReadiness.READY_WITH_WARNINGS
                if (
                    suitability.status == TargetSuitabilityStatus.SUITABLE_WITH_WARNINGS
                    or dedup_warnings
                )
                else PlanningReadiness.READY
            )
            is_ready = True
            guidance = self._build_guidance(
                request=request,
                profile=profile,
                interpretation=interpretation,
                complexity=complexity,
                uncertainty=uncertainty,
                warnings=dedup_warnings,
            )

        _TASK_LOGGER.info(
            "d3_assessed dataset_id=%s version_id=%s task_type=%s suitability=%s "
            "complexity=%s uncertainty=%s readiness=%s",
            req_ref.dataset_id,
            req_ref.dataset_version,
            interpretation.task_type.value,
            suitability.status.value,
            complexity.level.value,
            uncertainty.level.value,
            readiness.value,
        )

        return TaskUnderstandingAssessment(
            assessment_id=_new_assessment_id(),
            request_id=request.request_id,
            run_id=run_id,
            task_id=task_id,
            dataset_reference=req_ref,
            profile_id=profile.profile_id,
            rule_version=self._settings.rule_version,
            assessed_at=utc_now(),
            supersedes_assessment_id=(
                previous_assessment.assessment_id if previous_assessment is not None else None
            ),
            task_interpretation=interpretation,
            target_suitability=suitability,
            complexity=complexity,
            uncertainty=uncertainty,
            planning_readiness=readiness,
            is_planning_ready=is_ready,
            block_reasons=dedup_blocks,
            required_user_actions=dedup_actions,
            warnings=dedup_warnings,
            planning_guidance=guidance,
        )

    def _interpret_task_type(
        self,
        *,
        request: NormalizedUserRequest,
        profile: DatasetProfile,
        clarifier: SanitizedObjectiveClarifier | None,
        sanitized_context: Mapping[str, Any] | None,
        privacy_decision: PrivacyDecisionReference | None,
    ) -> TaskInterpretation:
        obj_hint, obj_reasons = detect_objective_task_hint(request.objective_original)
        explicit_task_conf = next(
            (c for c in request.confirmations if c.field_name == "task_hint"), None
        )
        source = (
            explicit_task_conf.source
            if explicit_task_conf is not None
            else DecisionSource.SYSTEM_DETECTED
        )

        evidence: list[str] = list(obj_reasons)
        conflicts: list[str] = []
        used_llm = False
        llm_note: str | None = None

        if obj_hint == SupportedTaskHint.UNSUPPORTED:
            return TaskInterpretation(
                objective_original=request.objective_original,
                task_type=TaskType.UNSUPPORTED,
                requested_hint=request.task_hint,
                source=source,
                evidence=tuple(evidence),
                conflicts=("Objective text references an unsupported task outside MVP scope",),
            )

        if (
            obj_hint in {SupportedTaskHint.CLASSIFICATION, SupportedTaskHint.REGRESSION}
            and obj_hint != request.task_hint
            and source != DecisionSource.EXPLICIT_USER
        ):
            conflicts.append(
                f"Objective cues indicate '{obj_hint.value}' while request task_hint is "
                f"'{request.task_hint.value}'"
            )

        # Optional LLM assistance only when objective text itself is ambiguous/unspecified.
        if obj_hint == SupportedTaskHint.UNSPECIFIED and clarifier is not None:
            if (
                privacy_decision is None
                or privacy_decision.status
                not in {PrivacyDecisionStatus.APPROVED, PrivacyDecisionStatus.REDACTED_APPROVED}
                or sanitized_context is None
            ):
                raise DataError(
                    make_task_error(
                        TaskErrorCode.PRIVACY_CONTEXT_REQUIRED,
                        "Optional D3 LLM assistance requires D4-approved sanitized context",
                        category=ErrorCategory.PRIVACY,
                    )
                )
            try:
                clarification = clarifier.clarify_objective(
                    objective_text=request.objective_original,
                    sanitized_context=sanitized_context,
                    privacy_decision=privacy_decision,
                )
                used_llm = True
                llm_note = clarification.clarification_note
                if clarification.still_ambiguous:
                    conflicts.append(
                        f"Optional LLM clarifier confirmed ambiguity: {llm_note}"
                    )
                elif (
                    clarification.suggested_task_hint != SupportedTaskHint.UNSPECIFIED
                    and clarification.suggested_task_hint != request.task_hint
                    and source != DecisionSource.EXPLICIT_USER
                ):
                    conflicts.append(
                        "Optional LLM clarification conflicted with request task_hint "
                        "(deterministic conflict preserved)"
                    )
                else:
                    evidence.append(f"Advisory sanitized LLM note: {llm_note}")
            except Exception as exc:  # noqa: BLE001
                used_llm = True
                llm_note = f"Optional LLM clarifier unavailable ({type(exc).__name__})"
                evidence.append(llm_note)

        if obj_hint == SupportedTaskHint.UNSPECIFIED and source != DecisionSource.EXPLICIT_USER:
            conflicts.append("Objective text does not clearly specify classification or regression")

        if conflicts:
            return TaskInterpretation(
                objective_original=request.objective_original,
                task_type=TaskType.AMBIGUOUS,
                requested_hint=request.task_hint,
                source=source,
                evidence=tuple(evidence),
                conflicts=tuple(conflicts),
                used_llm_assistance=used_llm,
                llm_assistance_note=llm_note,
            )

        target_prof = profile.target_profile
        if request.task_hint == SupportedTaskHint.REGRESSION:
            evidence.append("Resolved supervised regression task")
            return TaskInterpretation(
                objective_original=request.objective_original,
                task_type=TaskType.REGRESSION,
                requested_hint=request.task_hint,
                source=source,
                evidence=tuple(evidence),
                used_llm_assistance=used_llm,
                llm_assistance_note=llm_note,
            )

        # Supervised classification: distinguish binary vs multiclass from D2 evidence.
        if target_prof is not None and target_prof.unique_count == 2:
            task_type = TaskType.BINARY_CLASSIFICATION
            evidence.append("Target has 2 distinct classes -> binary classification")
        elif target_prof is not None and target_prof.unique_count > 2:
            task_type = TaskType.MULTICLASS_CLASSIFICATION
            evidence.append(
                f"Target has {target_prof.unique_count} distinct classes -> "
                "multiclass classification"
            )
        else:
            task_type = TaskType.UNRESOLVED
            conflicts.append("Target cardinality cannot support supervised classification")

        return TaskInterpretation(
            objective_original=request.objective_original,
            task_type=task_type,
            requested_hint=request.task_hint,
            source=source,
            evidence=tuple(evidence),
            conflicts=tuple(conflicts),
            used_llm_assistance=used_llm,
            llm_assistance_note=llm_note,
        )

    def _assess_target_suitability(
        self,
        *,
        request: NormalizedUserRequest,
        profile: DatasetProfile,
        interpretation: TaskInterpretation,
    ) -> TargetSuitabilityReport:
        tp = profile.target_profile
        if tp is None or profile.target_accuracy.label in {
            AccuracyLabel.UNAVAILABLE,
            AccuracyLabel.INCOMPLETE,
        }:
            label = (
                profile.target_accuracy.label
                if tp is None
                else tp.accuracy.label
            )
            return TargetSuitabilityReport(
                target_column=request.target_column,
                status=TargetSuitabilityStatus.UNSUITABLE,
                target_accuracy_label=label,
                evidence=("Target profile evidence is unavailable or incomplete",),
                blocking_issues=(
                    "Required D2 target profile evidence is missing or incomplete; cannot verify "
                    "target suitability",
                ),
            )

        evidence: list[str] = [
            f"Target type={tp.logical_type.value}, unique={tp.unique_count}, "
            f"missing={tp.missing_pct:.2f}%"
        ]
        warnings: list[str] = []
        blocking: list[str] = []

        if tp.non_missing_count == 0:
            blocking.append(f"Confirmed target '{tp.target_column}' is completely empty")
        elif tp.non_missing_count < self._settings.min_rows_for_modeling:
            blocking.append(
                f"Target '{tp.target_column}' has only {tp.non_missing_count} non-missing rows "
                f"(minimum {self._settings.min_rows_for_modeling})"
            )

        if tp.unique_count <= 1 and tp.non_missing_count > 0:
            blocking.append(
                f"Confirmed target '{tp.target_column}' is constant (only {tp.unique_count} "
                "unique value)"
            )

        if tp.missing_pct >= self._settings.max_target_missing_block_pct:
            blocking.append(
                f"Target missingness ({tp.missing_pct:.1f}%) exceeds blocking threshold "
                f"({self._settings.max_target_missing_block_pct:.1f}%)"
            )
        elif tp.missing_pct > self._settings.max_target_missing_warning_pct:
            warnings.append(
                f"Target has {tp.missing_pct:.1f}% missing values; rows with missing targets "
                "must be excluded during supervised training"
            )

        if blocking:
            return TargetSuitabilityReport(
                target_column=tp.target_column,
                status=TargetSuitabilityStatus.UNSUITABLE,
                target_accuracy_label=tp.accuracy.label,
                evidence=tuple(evidence),
                warnings=tuple(warnings),
                blocking_issues=tuple(blocking),
            )

        if request.task_hint == SupportedTaskHint.REGRESSION:
            validity = tp.numeric_validity_ratio if tp.numeric_validity_ratio is not None else 0.0
            if tp.logical_type not in {LogicalColumnType.INTEGER, LogicalColumnType.FLOAT} or (
                validity < 0.95
            ):
                return TargetSuitabilityReport(
                    target_column=tp.target_column,
                    status=TargetSuitabilityStatus.UNSUITABLE,
                    target_accuracy_label=tp.accuracy.label,
                    evidence=tuple(evidence),
                    warnings=tuple(warnings),
                    blocking_issues=(
                        f"Regression target '{tp.target_column}' is not validly numeric "
                        f"(type={tp.logical_type.value}, validity={validity:.2f})",
                    ),
                )
            if tp.unique_count == 2:
                return TargetSuitabilityReport(
                    target_column=tp.target_column,
                    status=TargetSuitabilityStatus.REQUIRES_CLARIFICATION,
                    target_accuracy_label=tp.accuracy.label,
                    evidence=tuple(evidence),
                    warnings=tuple(warnings),
                    blocking_issues=(
                        f"Target '{tp.target_column}' has only 2 unique values for regression; "
                        "confirm whether binary classification was intended",
                    ),
                )
            if tp.unique_count < self._settings.regression_min_unique_values:
                warnings.append(
                    f"Regression target '{tp.target_column}' has low distinct count "
                    f"({tp.unique_count})"
                )
            if (
                tp.numeric_summary is not None
                and tp.numeric_summary.outlier_indicator is not None
                and tp.numeric_summary.outlier_indicator.outlier_count > 0
            ):
                warnings.append(
                    f"Regression target contains "
                    f"{tp.numeric_summary.outlier_indicator.outlier_count} IQR extreme values"
                )
        else:
            # Classification target checks.
            if tp.logical_type in {LogicalColumnType.DATE_LIKE}:
                return TargetSuitabilityReport(
                    target_column=tp.target_column,
                    status=TargetSuitabilityStatus.UNSUITABLE,
                    target_accuracy_label=tp.accuracy.label,
                    evidence=tuple(evidence),
                    blocking_issues=("Date-like target is unsuitable for classification",),
                )
            unique_ratio = (
                tp.unique_count / tp.non_missing_count if tp.non_missing_count > 0 else 0.0
            )
            if (
                tp.logical_type == LogicalColumnType.FLOAT
                and tp.unique_count > 10
                and unique_ratio >= self._settings.classification_suspect_continuous_unique_ratio
            ):
                return TargetSuitabilityReport(
                    target_column=tp.target_column,
                    status=TargetSuitabilityStatus.REQUIRES_CLARIFICATION,
                    target_accuracy_label=tp.accuracy.label,
                    evidence=tuple(evidence),
                    blocking_issues=(
                        f"Classification target '{tp.target_column}' appears continuous "
                        f"(float, {tp.unique_count} unique values); confirm regression vs "
                        "classification",
                    ),
                )
            if tp.unique_count > self._settings.classification_high_cardinality_max_classes:
                return TargetSuitabilityReport(
                    target_column=tp.target_column,
                    status=TargetSuitabilityStatus.UNSUITABLE,
                    target_accuracy_label=tp.accuracy.label,
                    evidence=tuple(evidence),
                    blocking_issues=(
                        f"Classification target '{tp.target_column}' has {tp.unique_count} "
                        "classes, exceeding max "
                        f"{self._settings.classification_high_cardinality_max_classes}",
                    ),
                )
            if tp.is_imbalanced:
                warnings.append(
                    f"Target exhibits class imbalance (ratio={tp.imbalance_ratio})"
                )
            if tp.rare_classes:
                warnings.append(
                    f"Target has {len(tp.rare_classes)} rare class(es) requiring stratified CV care"
                )

        if (
            interpretation.task_type == TaskType.AMBIGUOUS
            and not blocking
        ):
            status = (
                TargetSuitabilityStatus.SUITABLE_WITH_WARNINGS
                if warnings
                else TargetSuitabilityStatus.SUITABLE
            )
        else:
            status = (
                TargetSuitabilityStatus.SUITABLE_WITH_WARNINGS
                if warnings
                else TargetSuitabilityStatus.SUITABLE
            )

        return TargetSuitabilityReport(
            target_column=tp.target_column,
            status=status,
            target_accuracy_label=tp.accuracy.label,
            evidence=tuple(evidence),
            warnings=tuple(warnings),
        )

    def _assess_complexity(
        self,
        *,
        profile: DatasetProfile,
        interpretation: TaskInterpretation,
        suitability: TargetSuitabilityReport,
        resource_budget: BudgetReference | None,
    ) -> ComplexityAssessment:
        indicators: list[DifficultyIndicator] = []
        rules: list[str] = []
        score = 0

        # 1. Scale / Row count.
        if profile.row_count >= self._settings.large_dataset_rows:
            score += 2
            indicators.append(
                DifficultyIndicator(
                    indicator_name="dataset_scale",
                    level=ComplexityLevel.HIGH,
                    evidence=f"{profile.row_count} rows >= {self._settings.large_dataset_rows}",
                    source="D2",
                )
            )
            rules.append("large_row_count(+2)")
        elif profile.row_count < self._settings.small_dataset_rows:
            score += 1
            indicators.append(
                DifficultyIndicator(
                    indicator_name="small_sample_regime",
                    level=ComplexityLevel.MEDIUM,
                    evidence=f"{profile.row_count} rows < {self._settings.small_dataset_rows}",
                    source="D2",
                )
            )
            rules.append("small_sample_size(+1)")
        else:
            indicators.append(
                DifficultyIndicator(
                    indicator_name="dataset_scale",
                    level=ComplexityLevel.LOW,
                    evidence=f"Moderate dataset size ({profile.row_count} rows)",
                    source="D2",
                )
            )
            rules.append("moderate_row_count(+0)")

        # 2. Dimensionality.
        feature_count = max(0, profile.column_count - 1)
        if feature_count >= self._settings.high_feature_count:
            score += 2
            indicators.append(
                DifficultyIndicator(
                    indicator_name="feature_dimensionality",
                    level=ComplexityLevel.HIGH,
                    evidence=f"{feature_count} features >= {self._settings.high_feature_count}",
                    source="D2",
                )
            )
            rules.append("high_feature_count(+2)")
        elif feature_count >= self._settings.medium_feature_count:
            score += 1
            indicators.append(
                DifficultyIndicator(
                    indicator_name="feature_dimensionality",
                    level=ComplexityLevel.MEDIUM,
                    evidence=f"{feature_count} features >= {self._settings.medium_feature_count}",
                    source="D2",
                )
            )
            rules.append("medium_feature_count(+1)")

        # 3. Feature heterogeneity & high cardinality.
        feature_cols = [
            c for c in profile.columns if c.column_name != profile.confirmed_target_column
        ]
        distinct_types = {c.logical_type for c in feature_cols if not c.is_empty}
        high_card_cols = [c for c in feature_cols if c.is_high_cardinality]
        if len(distinct_types) >= 3 or high_card_cols:
            score += 1
            indicators.append(
                DifficultyIndicator(
                    indicator_name="feature_heterogeneity",
                    level=ComplexityLevel.MEDIUM,
                    evidence=(
                        f"{len(distinct_types)} logical feature types; "
                        f"{len(high_card_cols)} high-cardinality column(s)"
                    ),
                    source="D2",
                )
            )
            rules.append("heterogeneous_or_high_cardinality_features(+1)")

        # 4. Missingness & quality warnings.
        if (
            profile.missingness.overall_missing_pct >= 10.0
            or profile.missingness.high_missingness_columns
        ):
            score += 1
            indicators.append(
                DifficultyIndicator(
                    indicator_name="missingness_burden",
                    level=ComplexityLevel.MEDIUM,
                    evidence=f"Overall missingness {profile.missingness.overall_missing_pct:.2f}%",
                    source="D2",
                )
            )
            rules.append("elevated_missingness(+1)")

        if profile.leakage_indicators:
            score += 1
            indicators.append(
                DifficultyIndicator(
                    indicator_name="potential_leakage_risk",
                    level=ComplexityLevel.MEDIUM,
                    evidence=f"{len(profile.leakage_indicators)} suspicious/ID feature warning(s)",
                    source="D2",
                )
            )
            rules.append("leakage_or_identifier_warnings(+1)")

        # 5. Target difficulty (multiclass or strong imbalance).
        tp = profile.target_profile
        if tp is not None:
            if (
                interpretation.task_type == TaskType.MULTICLASS_CLASSIFICATION
                and tp.unique_count >= 5
            ) or (
                tp.imbalance_ratio is not None
                and tp.imbalance_ratio >= self._settings.imbalance_high_ratio
            ):
                score += 2
                indicators.append(
                    DifficultyIndicator(
                        indicator_name="target_complexity",
                        level=ComplexityLevel.HIGH,
                        evidence=(
                            f"Target classes={tp.unique_count}, "
                            f"imbalance_ratio={tp.imbalance_ratio}"
                        ),
                        source="D2",
                    )
                )
                rules.append("multiclass_or_severe_imbalance(+2)")
            elif tp.is_imbalanced or tp.rare_classes:
                score += 1
                indicators.append(
                    DifficultyIndicator(
                        indicator_name="target_complexity",
                        level=ComplexityLevel.MEDIUM,
                        evidence="Target has moderate imbalance or rare classes",
                        source="D2",
                    )
                )
                rules.append("moderate_imbalance_or_rare_classes(+1)")

        # 6. F1/A1 resource constraint pressure.
        if resource_budget is not None and (
            (resource_budget.timeout_seconds is not None and resource_budget.timeout_seconds < 60.0)
            or (resource_budget.max_candidates is not None and resource_budget.max_candidates <= 2)
        ):
            score += 1
            indicators.append(
                DifficultyIndicator(
                    indicator_name="resource_budget_pressure",
                    level=ComplexityLevel.MEDIUM,
                    evidence="Tight time or candidate budget constrains exploration",
                    source="F1",
                )
            )
            rules.append("tight_resource_budget(+1)")

        if score >= self._settings.complexity_high_score_threshold:
            level = ComplexityLevel.HIGH
        elif score >= self._settings.complexity_medium_score_threshold:
            level = ComplexityLevel.MEDIUM
        else:
            level = ComplexityLevel.LOW

        rules.append(f"total_score={score}->{level.value}")
        if suitability.status == TargetSuitabilityStatus.UNSUITABLE:
            rules.append("target_unsuitable_note")

        return ComplexityAssessment(
            level=level,
            rule_version=self._settings.rule_version,
            indicators=tuple(indicators),
            contributing_rules=tuple(rules),
        )

    def _assess_uncertainty(
        self,
        *,
        profile: DatasetProfile,
        interpretation: TaskInterpretation,
        suitability: TargetSuitabilityReport,
    ) -> UncertaintyAssessment:
        reasons: list[str] = []
        affected_labels: set[AccuracyLabel] = set()
        score = 0

        if interpretation.task_type in {
            TaskType.AMBIGUOUS,
            TaskType.UNRESOLVED,
            TaskType.UNSUPPORTED,
        }:
            score += 3
            reasons.append("Objective or task type is ambiguous, conflicting, or unsupported")

        if suitability.status in {
            TargetSuitabilityStatus.REQUIRES_CLARIFICATION,
            TargetSuitabilityStatus.UNSUITABLE,
        }:
            score += 2
            reasons.append("Target suitability could not be cleanly confirmed")

        acc_labels = (
            profile.schema_accuracy.label,
            profile.distributions_accuracy.label,
            profile.target_accuracy.label,
            profile.duplicates.duplicate_rows_accuracy.label,
        )
        for lbl in acc_labels:
            if lbl != AccuracyLabel.EXACT:
                affected_labels.add(lbl)

        if profile.status == ProfilingStatus.PARTIAL or AccuracyLabel.INCOMPLETE in acc_labels:
            score += 2
            reasons.append("D2 profile contains Incomplete checks due to resource constraints")
        if AccuracyLabel.UNAVAILABLE in acc_labels:
            score += 2
            reasons.append("D2 profile contains Unavailable checks")
        if AccuracyLabel.ESTIMATED in acc_labels:
            score += 1
            reasons.append(
                "D2 distribution summaries are Estimated from bounded sampling rather than "
                "full data"
            )

        if profile.leakage_indicators:
            score += 1
            reasons.append("Potential leakage/identifier warnings require downstream validation")

        if interpretation.used_llm_assistance:
            reasons.append("Natural-language objective required advisory clarification")

        if score >= self._settings.uncertainty_high_score_threshold:
            level = UncertaintyLevel.HIGH
        elif score >= self._settings.uncertainty_medium_score_threshold:
            level = UncertaintyLevel.MEDIUM
        else:
            level = UncertaintyLevel.LOW
            if not reasons:
                reasons.append("Clear objective, complete Exact D2 evidence, and compatible target")

        return UncertaintyAssessment(
            level=level,
            reasons=tuple(dict.fromkeys(reasons)),
            affected_accuracy_labels=tuple(sorted(affected_labels, key=lambda x: x.value)),
        )

    def _build_guidance(
        self,
        *,
        request: NormalizedUserRequest,
        profile: DatasetProfile,
        interpretation: TaskInterpretation,
        complexity: ComplexityAssessment,
        uncertainty: UncertaintyAssessment,
        warnings: tuple[str, ...],
    ) -> DownstreamPlanningGuidance:
        if (
            complexity.level == ComplexityLevel.HIGH
            or uncertainty.level == UncertaintyLevel.HIGH
        ):
            scope = ExplorationScope.BROAD
        elif (
            complexity.level == ComplexityLevel.LOW
            and uncertainty.level == UncertaintyLevel.LOW
        ):
            scope = ExplorationScope.NARROW
        else:
            scope = ExplorationScope.BALANCED

        metric_hint = request.metric_preference
        if metric_hint is None:
            if interpretation.task_type == TaskType.BINARY_CLASSIFICATION:
                metric_hint = (
                    "f1"
                    if (profile.target_profile is not None and profile.target_profile.is_imbalanced)
                    else "roc_auc"
                )
            elif interpretation.task_type == TaskType.MULTICLASS_CLASSIFICATION:
                metric_hint = "f1_macro"
            else:
                metric_hint = "rmse"

        eval_notes: list[str] = []
        prep_notes: list[str] = []
        if interpretation.task_type in {
            TaskType.BINARY_CLASSIFICATION,
            TaskType.MULTICLASS_CLASSIFICATION,
        }:
            eval_notes.append("Use stratified cross-validation preserving class proportions")
            if profile.target_profile is not None and profile.target_profile.is_imbalanced:
                eval_notes.append("Account for class imbalance via stratification or class weights")
        else:
            eval_notes.append("Use k-fold cross-validation on regression target")

        if profile.missingness.total_missing_cells > 0:
            prep_notes.append("Include deterministic imputation for missing feature values")
        if any(
            c.is_high_cardinality
            for c in profile.columns
            if c.column_name != request.target_column
        ):
            prep_notes.append(
                "Handle high-cardinality categorical columns within pipeline bounds"
            )
        if profile.duplicates.redundant_feature_pairs:
            prep_notes.append(
                "Consider correlated numeric feature pairs during preprocessing/selection"
            )

        leak_cols = tuple(sorted({ind.column_name for ind in profile.leakage_indicators}))
        if leak_cols:
            eval_notes.append(
                "Review flagged identifier/suspicious features prior to candidate execution"
            )

        return DownstreamPlanningGuidance(
            task_type=interpretation.task_type,
            confirmed_target_column=request.target_column,
            exploration_scope=scope,
            complexity_level=complexity.level,
            uncertainty_level=uncertainty.level,
            recommended_metric_hint=metric_hint,
            evaluation_considerations=tuple(eval_notes),
            preprocessing_considerations=tuple(prep_notes),
            leakage_review_columns=leak_cols,
            warnings=warnings,
        )


def require_planning_ready(
    assessment: TaskUnderstandingAssessment,
    *,
    expected_dataset_reference: DatasetReference | None = None,
) -> DownstreamPlanningGuidance:
    """Enforce D3's strict blocking gate before downstream planning consumes guidance."""
    if expected_dataset_reference is not None:
        ref = assessment.dataset_reference
        if (
            ref.dataset_id != expected_dataset_reference.dataset_id
            or ref.dataset_version != expected_dataset_reference.dataset_version
            or (
                expected_dataset_reference.fingerprint_sha256 is not None
                and ref.fingerprint_sha256 is not None
                and ref.fingerprint_sha256 != expected_dataset_reference.fingerprint_sha256
            )
        ):
            raise DataError(
                make_task_error(
                    TaskErrorCode.STALE_ASSESSMENT,
                    "D3 assessment does not match the active dataset version",
                    category=ErrorCategory.VALIDATION,
                    details={
                        "assessment_id": assessment.assessment_id,
                        "expected_version": expected_dataset_reference.dataset_version,
                        "assessment_version": ref.dataset_version,
                    },
                )
            )

    if (
        not assessment.is_planning_ready
        or assessment.planning_readiness == PlanningReadiness.BLOCKED
    ):
        raise DataError(
            make_task_error(
                TaskErrorCode.BLOCKED_ASSESSMENT,
                "Downstream planning is blocked by D3 assessment until unresolved issues are "
                "corrected and reassessed",
                category=ErrorCategory.VALIDATION,
                details={
                    "assessment_id": assessment.assessment_id,
                    "block_reasons": list(assessment.block_reasons),
                    "required_user_actions": list(assessment.required_user_actions),
                },
            )
        )

    assert assessment.planning_guidance is not None
    return assessment.planning_guidance
