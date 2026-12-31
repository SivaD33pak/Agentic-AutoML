"""M4.4 — Two-stage AssessmentController & ReliabilityResultCollector."""

from __future__ import annotations

import time
import uuid

import pandas as pd
from sklearn.pipeline import Pipeline

from agentic_automl.contracts import (
    CorrelationId,
    DatasetReference,
    ErrorCategory,
    RunId,
)
from agentic_automl.evaluation.calibration import CalibrationAnalyzer, StabilityAnalyzer
from agentic_automl.evaluation.explainability import (
    ClassDiagnosticsAnalyzer,
    ShapExplanationEngine,
)
from agentic_automl.evaluation.reliability_schemas import (
    AssessmentStage,
    DiagnosticStatus,
    PartitionKind,
    ReliabilityAssessmentConfig,
    ReliabilityAssessmentResult,
    ReliabilityError,
    ReliabilityErrorCode,
    make_reliability_error,
)
from agentic_automl.evaluation.robustness import RobustnessTester
from agentic_automl.evaluation.settings import EvaluationSettings
from agentic_automl.pipelines import PipelineTaskType


class AssessmentController:
    """Orchestrates bounded M4 pre-selection assessments and post-selection explanations."""

    def __init__(self, settings: EvaluationSettings | None = None) -> None:
        self._settings = settings if settings is not None else EvaluationSettings()
        self._robustness = RobustnessTester(self._settings)
        self._stability = StabilityAnalyzer(self._settings)
        self._calibration = CalibrationAnalyzer(self._settings)
        self._class_diag = ClassDiagnosticsAnalyzer()
        self._shap = ShapExplanationEngine(self._settings)

    def _guard_partition(self, config: ReliabilityAssessmentConfig) -> None:
        if config.partition_kind == PartitionKind.FINAL_TEST:
            raise ReliabilityError(
                make_reliability_error(
                    ReliabilityErrorCode.FINAL_TEST_ACCESS_FORBIDDEN,
                    "M4 is strictly prohibited from accessing the untouched FINAL_TEST partition",
                    category=ErrorCategory.PRIVACY,
                )
            )

    def assess_pre_selection(
        self,
        *,
        run_id: RunId,
        candidate_id: str,
        correlation_id: CorrelationId,
        dataset_reference: DatasetReference,
        pipeline_config_hash: str,
        task_type: PipelineTaskType,
        primary_metric: str,
        numerical_columns: tuple[str, ...],
        fitted_pipeline: Pipeline,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        config: ReliabilityAssessmentConfig | None = None,
    ) -> ReliabilityAssessmentResult:
        """Run policy-triggered pre-selection diagnostics on permitted dev/val data."""
        cfg = (
            config
            if config is not None
            else ReliabilityAssessmentConfig(stage=AssessmentStage.PRE_SELECTION, run_shap=False)
        )
        self._guard_partition(cfg)
        if cfg.stage != AssessmentStage.PRE_SELECTION:
            raise ReliabilityError(
                make_reliability_error(
                    ReliabilityErrorCode.INVALID_CONTEXT,
                    "assess_pre_selection requires stage=PRE_SELECTION",
                    category=ErrorCategory.VALIDATION,
                )
            )
        if not cfg.policy_triggered:
            raise ReliabilityError(
                make_reliability_error(
                    ReliabilityErrorCode.INVALID_CONTEXT,
                    "Pre-selection M4 assessment requires M3 policy trigger",
                    category=ErrorCategory.VALIDATION,
                )
            )
        return self._run_assessments(
            run_id=run_id,
            candidate_id=candidate_id,
            correlation_id=correlation_id,
            dataset_reference=dataset_reference,
            pipeline_config_hash=pipeline_config_hash,
            task_type=task_type,
            primary_metric=primary_metric,
            numerical_columns=numerical_columns,
            fitted_pipeline=fitted_pipeline,
            X_val=X_val,
            y_val=y_val,
            X_background=X_val,
            config=cfg,
        )

    def explain_post_selection(
        self,
        *,
        run_id: RunId,
        selected_candidate_id: str,
        selection_record_id: str,
        correlation_id: CorrelationId,
        dataset_reference: DatasetReference,
        pipeline_config_hash: str,
        task_type: PipelineTaskType,
        primary_metric: str,
        numerical_columns: tuple[str, ...],
        fitted_pipeline: Pipeline,
        X_dev_train: pd.DataFrame,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        config: ReliabilityAssessmentConfig | None = None,
    ) -> ReliabilityAssessmentResult:
        """Produce descriptive post-selection explanations (never reopens selection)."""
        cfg = (
            config
            if config is not None
            else ReliabilityAssessmentConfig(
                stage=AssessmentStage.POST_SELECTION,
                selection_record_id=selection_record_id,
                selected_candidate_id=selected_candidate_id,
                run_shap=True,
            )
        )
        self._guard_partition(cfg)
        if cfg.stage != AssessmentStage.POST_SELECTION:
            raise ReliabilityError(
                make_reliability_error(
                    ReliabilityErrorCode.INVALID_CONTEXT,
                    "explain_post_selection requires stage=POST_SELECTION",
                    category=ErrorCategory.VALIDATION,
                )
            )
        if cfg.selected_candidate_id and cfg.selected_candidate_id != selected_candidate_id:
            raise ReliabilityError(
                make_reliability_error(
                    ReliabilityErrorCode.INVALID_CONTEXT,
                    "Post-selection explanation candidate mismatch against M3 SelectionRecord",
                    category=ErrorCategory.VALIDATION,
                )
            )
        return self._run_assessments(
            run_id=run_id,
            candidate_id=selected_candidate_id,
            correlation_id=correlation_id,
            dataset_reference=dataset_reference,
            pipeline_config_hash=pipeline_config_hash,
            task_type=task_type,
            primary_metric=primary_metric,
            numerical_columns=numerical_columns,
            fitted_pipeline=fitted_pipeline,
            X_val=X_val,
            y_val=y_val,
            X_background=X_dev_train,
            config=cfg.model_copy(
                update={
                    "selection_record_id": selection_record_id,
                    "selected_candidate_id": selected_candidate_id,
                }
            ),
        )

    def _run_assessments(
        self,
        *,
        run_id: RunId,
        candidate_id: str,
        correlation_id: CorrelationId,
        dataset_reference: DatasetReference,
        pipeline_config_hash: str,
        task_type: PipelineTaskType,
        primary_metric: str,
        numerical_columns: tuple[str, ...],
        fitted_pipeline: Pipeline,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        X_background: pd.DataFrame,
        config: ReliabilityAssessmentConfig,
    ) -> ReliabilityAssessmentResult:
        started = time.monotonic()
        rob = (
            self._robustness.assess(
                fitted_pipeline=fitted_pipeline,
                X_val=X_val,
                y_val=y_val,
                numerical_columns=numerical_columns,
                task_type=task_type,
                primary_metric=primary_metric,
                max_rows=config.max_perturbation_rows,
                random_seed=config.random_seed,
            )
            if config.run_robustness
            else None
        )
        stab = (
            self._stability.assess(
                fitted_pipeline=fitted_pipeline,
                X_val=X_val,
                y_val=y_val,
                task_type=task_type,
                primary_metric=primary_metric,
                random_seed=config.random_seed,
            )
            if config.run_stability
            else None
        )
        cal = (
            self._calibration.assess(
                fitted_pipeline=fitted_pipeline,
                X_val=X_val,
                y_val=y_val,
                task_type=task_type,
                n_bins=config.calibration_n_bins,
            )
            if config.run_calibration
            else None
        )
        cls_rep = (
            self._class_diag.assess(
                fitted_pipeline=fitted_pipeline,
                X_val=X_val,
                y_val=y_val,
                task_type=task_type,
            )
            if config.run_class_diagnostics
            else None
        )
        shap_rep = (
            self._shap.explain(
                fitted_pipeline=fitted_pipeline,
                X_background=X_background,
                X_explain=X_val,
                task_type=task_type,
                max_background_samples=config.max_shap_background_samples,
                max_explain_samples=config.max_shap_explain_samples,
                random_seed=config.random_seed,
                sensitive_columns=config.sensitive_columns,
                column_aliases=config.column_aliases,
            )
            if config.run_shap
            else None
        )

        sub_reports = [r for r in (rob, stab, cal, cls_rep, shap_rep) if r is not None]
        statuses = [r.status for r in sub_reports]
        if DiagnosticStatus.FAILED in statuses:
            overall = DiagnosticStatus.FAILED
        elif DiagnosticStatus.WARNING in statuses:
            overall = DiagnosticStatus.WARNING
        elif any(s == DiagnosticStatus.PASSED for s in statuses):
            overall = DiagnosticStatus.PASSED
        elif DiagnosticStatus.INCONCLUSIVE in statuses:
            overall = DiagnosticStatus.INCONCLUSIVE
        else:
            overall = DiagnosticStatus.UNSUPPORTED

        warnings: list[str] = []
        limitations: list[str] = []
        for rep in sub_reports:
            warnings.extend(rep.warnings)
            limitations.extend(rep.limitations)

        caveats = [
            f"Reliability/explainability evidence is scoped strictly to "
            f"{config.partition_kind.value} under bounded MVP conditions.",
        ]
        if shap_rep is not None:
            caveats.append(shap_rep.caveat)

        return ReliabilityAssessmentResult(
            assessment_id=f"rel_{uuid.uuid4().hex[:12]}",
            run_id=run_id,
            candidate_id=candidate_id,
            correlation_id=correlation_id,
            dataset_reference=dataset_reference,
            pipeline_config_hash=pipeline_config_hash,
            task_type=task_type,
            primary_metric=primary_metric,
            stage=config.stage,
            partition_used=config.partition_kind,
            selection_record_id=config.selection_record_id,
            overall_status=overall,
            can_select_candidate=False,
            reopens_selection=False,
            robustness=rob,
            stability=stab,
            calibration=cal,
            class_diagnostics=cls_rep,
            shap_explanations=shap_rep,
            caveats=tuple(caveats),
            limitations=tuple(dict.fromkeys(limitations)),
            warnings=tuple(dict.fromkeys(warnings)),
            duration_seconds=max(0.0, time.monotonic() - started),
        )
