"""M1.2 & M1.3 — Deterministic in-process training executor for dev/val and final test."""

from __future__ import annotations

import platform
import time
import warnings
from importlib import metadata as importlib_metadata
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline

from agentic_automl.contracts import ErrorCategory
from agentic_automl.data import DatasetProfile, TaskUnderstandingAssessment
from agentic_automl.pipelines import AssembledPipelineArtifact, AssemblyStatus
from agentic_automl.sandbox import is_sklearn_object_fitted
from agentic_automl.training.metrics import (
    EvaluationService,
    build_metric_identity,
    resolve_primary_metric,
)
from agentic_automl.training.schemas import (
    EvaluationScope,
    FinalTestEvaluationResult,
    FoldResult,
    MetricScoreSet,
    PartitionLabel,
    TrainingDiagnostics,
    TrainingError,
    TrainingErrorCode,
    TrainingJobRequest,
    TrainingJobStatus,
    TrainingResult,
    make_training_error,
)
from agentic_automl.training.settings import TrainingSettings
from agentic_automl.training.splits import SplitBundle, SplitManager


def collect_environment_versions() -> dict[str, str]:
    """Collect runtime Python and ML dependency versions for reproducibility provenance."""
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in ("scikit-learn", "numpy", "pandas", "optuna", "shap"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = "unavailable"
    return versions


def _predict_outputs(
    pipeline: Pipeline, X: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    y_pred = pipeline.predict(X)
    y_proba: np.ndarray | None = None
    y_score: np.ndarray | None = None
    if hasattr(pipeline, "predict_proba"):
        try:
            y_proba = pipeline.predict_proba(X)
        except (AttributeError, NotImplementedError):
            y_proba = None
    if y_proba is None and hasattr(pipeline, "decision_function"):
        try:
            y_score = pipeline.decision_function(X)
        except (AttributeError, NotImplementedError):
            y_score = None
    classes = getattr(pipeline, "classes_", None)
    return y_pred, y_proba, y_score, classes


def _extract_feature_frame(
    df: pd.DataFrame, *, job: TrainingJobRequest
) -> tuple[pd.DataFrame, pd.Series]:
    expected_cols = list(job.spec.columns.numerical_columns) + list(
        job.spec.columns.categorical_columns
    )
    missing = [c for c in [*expected_cols, job.target_column] if c not in df.columns]
    if missing:
        raise TrainingError(
            make_training_error(
                TrainingErrorCode.INCOMPATIBLE_INPUT,
                f"Dataset is missing {len(missing)} expected column(s) required by pipeline spec",
                category=ErrorCategory.VALIDATION,
                details={"missing_count": len(missing)},
            )
        )
    X = df[expected_cols].copy()
    y = df[job.target_column].copy()
    return X, y


def _collect_fit_warnings(
    caught: list[warnings.WarningMessage],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    conv: list[str] = []
    other: list[str] = []
    for w in caught:
        msg = f"{w.category.__name__}: {w.message}"
        if issubclass(w.category, ConvergenceWarning):
            if msg not in conv:
                conv.append(msg[:300])
        elif msg not in other and len(other) < 10:
            other.append(msg[:300])
    return tuple(conv), tuple(other)


class TrainingExecutor:
    """Executes leakage-safe fitting and metric evaluation on P3-assembled pipelines."""

    def __init__(
        self,
        settings: TrainingSettings | None = None,
        split_manager: SplitManager | None = None,
        evaluation_service: EvaluationService | None = None,
    ) -> None:
        self._settings = settings if settings is not None else TrainingSettings()
        self._split_manager = (
            split_manager if split_manager is not None else SplitManager(self._settings)
        )
        self._eval = (
            evaluation_service
            if evaluation_service is not None
            else EvaluationService(self._settings)
        )

    def _validate_assembled(self, assembled: AssembledPipelineArtifact) -> Pipeline:
        if assembled.result.status != AssemblyStatus.SUCCEEDED or assembled.pipeline is None:
            raise TrainingError(
                make_training_error(
                    TrainingErrorCode.INVALID_CONFIG,
                    "AssembledPipelineArtifact is not SUCCEEDED or pipeline is missing",
                    category=ErrorCategory.VALIDATION,
                )
            )
        if is_sklearn_object_fitted(assembled.pipeline):
            raise TrainingError(
                make_training_error(
                    TrainingErrorCode.INVALID_CONFIG,
                    "M1 requires a strictly unfitted P3 pipeline instance",
                    category=ErrorCategory.VALIDATION,
                )
            )
        return assembled.pipeline

    def execute_development(
        self,
        job: TrainingJobRequest,
        *,
        assembled: AssembledPipelineArtifact,
        df: pd.DataFrame,
        dataset_profile: DatasetProfile | None = None,
        task_assessment: TaskUnderstandingAssessment | None = None,
        return_fitted_dev_pipeline: bool = False,
    ) -> tuple[TrainingResult, Pipeline | None]:
        """Train & evaluate on development/validation folds without ever touching final test."""
        started = time.monotonic()
        if job.evaluation_scope != EvaluationScope.DEVELOPMENT_VALIDATION:
            raise TrainingError(
                make_training_error(
                    TrainingErrorCode.INVALID_CONFIG,
                    "execute_development requires DEVELOPMENT_VALIDATION evaluation_scope",
                    category=ErrorCategory.VALIDATION,
                )
            )

        live_pipeline = self._validate_assembled(assembled)
        initial_pipeline_id = id(live_pipeline)
        full_hash = assembled.result.full_config_hash
        assert full_hash is not None

        primary_metric = resolve_primary_metric(
            job.primary_metric,
            job.task_type,
            task_assessment=task_assessment,
        )
        X, y = _extract_feature_frame(df, job=job)
        split_bundle: SplitBundle = self._split_manager.plan_and_split(
            df,
            target_column=job.target_column,
            task_type=job.task_type,
            dataset_reference=job.dataset_reference,
            split_config=job.split_config,
            allow_final_test_access=False,
        )
        folds = split_bundle.dev_folds()
        metric_identity = build_metric_identity(
            metric_name=primary_metric,
            task_type=job.task_type,
            validation_protocol=split_bundle.manifest.strategy,
            split_id=split_bundle.manifest.split_id,
            dataset_version=job.dataset_reference.dataset_version,
            pipeline_config_hash=full_hash,
            partition_label=PartitionLabel.VALIDATION,
        )

        fold_results: list[FoldResult] = []
        all_conv_warnings: list[str] = []
        all_extra_warnings: list[str] = list(split_bundle.manifest.warnings)
        imb_warn = self._eval.check_imbalanced_accuracy_warning(
            primary_metric=primary_metric,
            task_type=job.task_type,
            dataset_profile=dataset_profile,
        )
        if imb_warn:
            all_extra_warnings.append(imb_warn)

        use_direct_fit = len(folds) == 1 and not return_fitted_dev_pipeline
        for idx, (tr_idx, va_idx) in enumerate(folds):
            fold_start = time.monotonic()
            # Use the exact live pipeline directly on single-split holdout, or clone per CV fold.
            fold_pipe = live_pipeline if use_direct_fit else clone(live_pipeline)
            X_tr = X.iloc[tr_idx]
            y_tr = y.iloc[tr_idx]
            X_va = X.iloc[va_idx]
            y_va = y.iloc[va_idx]

            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    fold_pipe.fit(X_tr, y_tr)
            except Exception as exc:
                raise TrainingError(
                    make_training_error(
                        TrainingErrorCode.FIT_FAILED,
                        f"Pipeline fit failed on fold {idx}: {type(exc).__name__}",
                        category=ErrorCategory.EXECUTION,
                        details={"fold_index": idx, "estimator_id": assembled.result.estimator_id},
                    )
                ) from exc

            conv_w, other_w = _collect_fit_warnings(caught)
            for cw in conv_w:
                if cw not in all_conv_warnings:
                    all_conv_warnings.append(cw)
            for ow in other_w:
                if ow not in all_extra_warnings:
                    all_extra_warnings.append(ow)

            try:
                tr_pred, tr_proba, tr_score, tr_cls = _predict_outputs(fold_pipe, X_tr)
                va_pred, va_proba, va_score, va_cls = _predict_outputs(fold_pipe, X_va)
            except Exception as exc:
                raise TrainingError(
                    make_training_error(
                        TrainingErrorCode.FIT_FAILED,
                        f"Pipeline predict failed on fold {idx}: {type(exc).__name__}",
                        category=ErrorCategory.EXECUTION,
                        details={"fold_index": idx},
                    )
                ) from exc

            train_scores: MetricScoreSet = self._eval.evaluate_predictions(
                y_true=y_tr,
                y_pred=tr_pred,
                y_proba=tr_proba,
                y_score=tr_score,
                classes=tr_cls,
                task_type=job.task_type,
                primary_metric=primary_metric,
            )
            val_scores: MetricScoreSet = self._eval.evaluate_predictions(
                y_true=y_va,
                y_pred=va_pred,
                y_proba=va_proba,
                y_score=va_score,
                classes=va_cls,
                task_type=job.task_type,
                primary_metric=primary_metric,
            )
            fold_results.append(
                FoldResult(
                    fold_index=idx,
                    train_rows=len(tr_idx),
                    val_rows=len(va_idx),
                    train_metrics=train_scores,
                    val_metrics=val_scores,
                    duration_seconds=max(0.0, time.monotonic() - fold_start),
                    warnings=conv_w + other_w,
                )
            )

        fitted_dev_pipe: Pipeline | None = None
        if return_fitted_dev_pipeline:
            dev_idx = split_bundle.dev_indices()
            try:
                with warnings.catch_warnings(record=True):
                    warnings.simplefilter("ignore")
                    live_pipeline.fit(X.iloc[dev_idx], y.iloc[dev_idx])
                fitted_dev_pipe = live_pipeline
            except Exception as exc:
                raise TrainingError(
                    make_training_error(
                        TrainingErrorCode.FIT_FAILED,
                        f"Development-partition fit failed: {type(exc).__name__}",
                        category=ErrorCategory.EXECUTION,
                    )
                ) from exc

        total_dur = max(0.0, time.monotonic() - started)
        train_agg, val_agg, diagnostics = self._eval.aggregate_fold_results(
            tuple(fold_results),
            primary_metric=primary_metric,
            task_type=job.task_type,
            total_duration_seconds=total_dur,
            convergence_warnings=tuple(all_conv_warnings),
            extra_warnings=tuple(all_extra_warnings),
            is_baseline=job.is_baseline,
            baseline_reference_score=job.baseline_reference_score,
        )
        status = (
            TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE
            if diagnostics.poor_performance
            else TrainingJobStatus.SUCCEEDED
        )
        same_obj = id(assembled.pipeline) == initial_pipeline_id

        result = TrainingResult(
            run_id=job.run_id,
            experiment_id=job.experiment_id,
            candidate_id=job.candidate_id,
            trial_id=job.trial_id,
            correlation_id=job.correlation_id,
            is_baseline=job.is_baseline,
            status=status,
            dataset_reference=job.dataset_reference,
            target_column=job.target_column,
            task_type=job.task_type,
            pipeline_spec_version=assembled.result.spec_version,
            registry_version=assembled.result.registry_version,
            pipeline_config_hash=full_hash,
            estimator_id=assembled.result.estimator_id,
            estimator_params=assembled.result.estimator_params,
            split_manifest=split_bundle.manifest,
            metric_identity=metric_identity,
            train_metrics=train_agg,
            validation_metrics=val_agg,
            fold_results=tuple(fold_results),
            diagnostics=diagnostics,
            environment_versions=collect_environment_versions(),
            random_seed=job.random_seed,
            same_pipeline_object_verified=same_obj,
            duration_seconds=total_dur,
        )
        return result, fitted_dev_pipe

    def execute_final_test_with_pipeline(
        self,
        job: TrainingJobRequest,
        *,
        assembled: AssembledPipelineArtifact,
        df: pd.DataFrame,
        task_assessment: TaskUnderstandingAssessment | None = None,
    ) -> tuple[FinalTestEvaluationResult, Pipeline]:
        """Fit on dev partition, evaluate ONCE on M3-authorized final test, return fitted model."""
        started = time.monotonic()
        if job.evaluation_scope != EvaluationScope.FINAL_TEST:
            raise TrainingError(
                make_training_error(
                    TrainingErrorCode.FINAL_TEST_UNAUTHORIZED,
                    "execute_final_test requires FINAL_TEST evaluation_scope",
                    category=ErrorCategory.PRIVACY,
                )
            )
        live_pipeline = self._validate_assembled(assembled)
        initial_pipeline_id = id(live_pipeline)
        full_hash = assembled.result.full_config_hash
        assert full_hash is not None

        primary_metric = resolve_primary_metric(
            job.primary_metric,
            job.task_type,
            task_assessment=task_assessment,
        )
        X, y = _extract_feature_frame(df, job=job)
        split_bundle = self._split_manager.plan_and_split(
            df,
            target_column=job.target_column,
            task_type=job.task_type,
            dataset_reference=job.dataset_reference,
            split_config=job.split_config,
            allow_final_test_access=True,
        )
        dev_idx, test_idx = split_bundle.final_test_partition(
            job.final_test_authorization,
            run_id=job.run_id,
            candidate_id=job.candidate_id,
            pipeline_config_hash=full_hash,
        )
        assert job.final_test_authorization is not None

        try:
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("ignore")
                live_pipeline.fit(X.iloc[dev_idx], y.iloc[dev_idx])
            y_pred, y_proba, y_score, classes = _predict_outputs(live_pipeline, X.iloc[test_idx])
        except Exception as exc:
            raise TrainingError(
                make_training_error(
                    TrainingErrorCode.FIT_FAILED,
                    f"Final-test fit or prediction failed: {type(exc).__name__}",
                    category=ErrorCategory.EXECUTION,
                )
            ) from exc

        test_scores = self._eval.evaluate_predictions(
            y_true=y.iloc[test_idx],
            y_pred=y_pred,
            y_proba=y_proba,
            y_score=y_score,
            classes=classes,
            task_type=job.task_type,
            primary_metric=primary_metric,
        )
        metric_identity = build_metric_identity(
            metric_name=primary_metric,
            task_type=job.task_type,
            validation_protocol=split_bundle.manifest.strategy,
            split_id=split_bundle.manifest.split_id,
            dataset_version=job.dataset_reference.dataset_version,
            pipeline_config_hash=full_hash,
            partition_label=PartitionLabel.FINAL_TEST,
        )
        result = FinalTestEvaluationResult(
            run_id=job.run_id,
            experiment_id=job.experiment_id,
            candidate_id=job.candidate_id,
            selection_record_id=job.final_test_authorization.selection_record_id,
            authorization_id=job.final_test_authorization.authorization_id,
            dataset_reference=job.dataset_reference,
            pipeline_config_hash=full_hash,
            split_manifest=split_bundle.manifest,
            metric_identity=metric_identity,
            test_metrics=test_scores,
            test_rows=len(test_idx),
            train_dev_rows=len(dev_idx),
            status=TrainingJobStatus.SUCCEEDED,
            duration_seconds=max(0.0, time.monotonic() - started),
            same_pipeline_object_verified=(id(assembled.pipeline) == initial_pipeline_id),
            environment_versions=collect_environment_versions(),
        )
        return result, live_pipeline

    def execute_final_test(
        self,
        job: TrainingJobRequest,
        *,
        assembled: AssembledPipelineArtifact,
        df: pd.DataFrame,
        task_assessment: TaskUnderstandingAssessment | None = None,
    ) -> FinalTestEvaluationResult:
        """Fit on development partition and evaluate ONCE on M3-authorized untouched final test."""
        result, _ = self.execute_final_test_with_pipeline(
            job,
            assembled=assembled,
            df=df,
            task_assessment=task_assessment,
        )
        return result

    def fit_finalized_selected_pipeline(
        self,
        job: TrainingJobRequest,
        *,
        assembled: AssembledPipelineArtifact,
        df: pd.DataFrame,
        selected_candidate_id: str,
        selection_locked: bool,
        locked_config_hash: str | None = None,
    ) -> Pipeline:
        """Fit M3-selected winner on development partition only for S3 packaging."""
        if not selection_locked or selected_candidate_id != job.candidate_id:
            raise TrainingError(
                make_training_error(
                    TrainingErrorCode.INVALID_CONFIG,
                    "Only an M3-locked selected candidate can be finalized for S3 packaging",
                    category=ErrorCategory.VALIDATION,
                )
            )
        live_pipeline = self._validate_assembled(assembled)
        full_hash = assembled.result.full_config_hash
        if locked_config_hash is not None and full_hash != locked_config_hash:
            raise TrainingError(
                make_training_error(
                    TrainingErrorCode.INVALID_CONFIG,
                    "Assembled pipeline config hash does not match M3 locked_config_hash",
                    category=ErrorCategory.VALIDATION,
                )
            )
        X, y = _extract_feature_frame(df, job=job)
        split_bundle = self._split_manager.plan_and_split(
            df,
            target_column=job.target_column,
            task_type=job.task_type,
            dataset_reference=job.dataset_reference,
            split_config=job.split_config,
            allow_final_test_access=False,
        )
        dev_idx = split_bundle.dev_indices()
        try:
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("ignore")
                live_pipeline.fit(X.iloc[dev_idx], y.iloc[dev_idx])
        except Exception as exc:
            raise TrainingError(
                make_training_error(
                    TrainingErrorCode.FIT_FAILED,
                    f"Finalized development fit failed: {type(exc).__name__}",
                    category=ErrorCategory.EXECUTION,
                )
            ) from exc
        return live_pipeline


def build_failure_training_result(
    job: TrainingJobRequest,
    *,
    assembled: AssembledPipelineArtifact,
    status: TrainingJobStatus,
    error_info: Any,
    duration_seconds: float,
) -> TrainingResult:
    """Create a structured failed TrainingResult preserving provenance and ErrorInfo."""
    full_hash = assembled.result.full_config_hash or job.spec.config_hash()
    return TrainingResult(
        run_id=job.run_id,
        experiment_id=job.experiment_id,
        candidate_id=job.candidate_id,
        trial_id=job.trial_id,
        correlation_id=job.correlation_id,
        is_baseline=job.is_baseline,
        status=status,
        dataset_reference=job.dataset_reference,
        target_column=job.target_column,
        task_type=job.task_type,
        pipeline_spec_version=assembled.result.spec_version,
        registry_version=assembled.result.registry_version,
        pipeline_config_hash=full_hash,
        estimator_id=assembled.result.estimator_id,
        estimator_params=assembled.result.estimator_params,
        diagnostics=TrainingDiagnostics(duration_seconds=duration_seconds),
        environment_versions=collect_environment_versions(),
        random_seed=job.random_seed,
        same_pipeline_object_verified=True,
        duration_seconds=duration_seconds,
        error=error_info,
    )
