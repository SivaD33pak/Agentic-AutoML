"""M1.3 — Deterministic metric calculation, identity preservation, and diagnostics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from agentic_automl.contracts import ErrorCategory
from agentic_automl.data import DatasetProfile, TaskUnderstandingAssessment
from agentic_automl.pipelines import PipelineTaskType
from agentic_automl.training.schemas import (
    FoldResult,
    MetricDirection,
    MetricIdentity,
    MetricScoreSet,
    PartitionLabel,
    SplitStrategyKind,
    TrainingDiagnostics,
    TrainingError,
    TrainingErrorCode,
    make_training_error,
)
from agentic_automl.training.settings import TrainingSettings

CLASSIFICATION_METRICS = frozenset(
    {"accuracy", "precision", "recall", "f1", "f1_macro", "f1_weighted", "roc_auc", "log_loss"}
)
REGRESSION_METRICS = frozenset({"mae", "mse", "rmse", "r2", "mape"})
MINIMIZE_METRICS = frozenset({"log_loss", "mae", "mse", "rmse", "mape"})


def resolve_primary_metric(
    requested_metric: str | None,
    task_type: PipelineTaskType,
    *,
    task_assessment: TaskUnderstandingAssessment | None = None,
) -> str:
    """Resolve authoritative primary metric, giving explicit user preference precedence."""
    if requested_metric is not None and requested_metric.strip():
        cleaned = requested_metric.strip().lower()
        allowed = (
            REGRESSION_METRICS
            if task_type == PipelineTaskType.REGRESSION
            else CLASSIFICATION_METRICS
        )
        if cleaned not in allowed:
            raise TrainingError(
                make_training_error(
                    TrainingErrorCode.INVALID_CONFIG,
                    f"Metric '{cleaned}' is incompatible with task '{task_type.value}'",
                    category=ErrorCategory.VALIDATION,
                )
            )
        return cleaned

    if (
        task_assessment is not None
        and task_assessment.planning_guidance is not None
        and task_assessment.planning_guidance.recommended_metric_hint
    ):
        hint = task_assessment.planning_guidance.recommended_metric_hint.strip().lower()
        allowed = (
            REGRESSION_METRICS
            if task_type == PipelineTaskType.REGRESSION
            else CLASSIFICATION_METRICS
        )
        if hint in allowed:
            return hint

    if task_type == PipelineTaskType.BINARY_CLASSIFICATION:
        return "f1"
    if task_type == PipelineTaskType.MULTICLASS_CLASSIFICATION:
        return "f1_macro"
    return "rmse"


def get_metric_direction(metric_name: str) -> MetricDirection:
    """Return optimization direction for a supported metric."""
    return (
        MetricDirection.MINIMIZE
        if metric_name.strip().lower() in MINIMIZE_METRICS
        else MetricDirection.MAXIMIZE
    )


def build_metric_identity(
    *,
    metric_name: str,
    task_type: PipelineTaskType,
    validation_protocol: SplitStrategyKind,
    split_id: str,
    dataset_version: str,
    pipeline_config_hash: str,
    partition_label: PartitionLabel,
) -> MetricIdentity:
    """Construct complete MetricIdentity record for downstream M3/M5 verification."""
    norm = metric_name.strip().lower()
    if task_type == PipelineTaskType.BINARY_CLASSIFICATION:
        averaging = "binary" if norm in {"precision", "recall", "f1"} else "none"
        multiclass_mode = "none"
    elif task_type == PipelineTaskType.MULTICLASS_CLASSIFICATION:
        if norm == "f1_weighted":
            averaging = "weighted"
        elif norm in {"precision", "recall", "f1", "f1_macro"}:
            averaging = "macro"
        else:
            averaging = "none"
        multiclass_mode = "ovr" if norm == "roc_auc" else "none"
    else:
        averaging = "none"
        multiclass_mode = "none"

    return MetricIdentity(
        metric_name=norm,
        direction=get_metric_direction(norm),
        averaging=averaging,
        multiclass_mode=multiclass_mode,
        task_type=task_type,
        validation_protocol=validation_protocol,
        split_id=split_id,
        dataset_version=dataset_version,
        pipeline_config_hash=pipeline_config_hash,
        partition_label=partition_label,
    )


def _finite_float(val: Any) -> float | None:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


class EvaluationService:
    """Deterministic metric computation, invalid-prediction checks, and overfit diagnostics."""

    def __init__(self, settings: TrainingSettings | None = None) -> None:
        self._settings = settings if settings is not None else TrainingSettings()

    def check_imbalanced_accuracy_warning(
        self,
        *,
        primary_metric: str,
        task_type: PipelineTaskType,
        dataset_profile: DatasetProfile | None,
    ) -> str | None:
        """Warn when accuracy alone is used on an imbalanced classification target."""
        if task_type == PipelineTaskType.REGRESSION or primary_metric != "accuracy":
            return None
        if dataset_profile is None or dataset_profile.target_profile is None:
            return None
        ratios = list(dataset_profile.target_profile.class_ratios.values())
        if ratios and (
            dataset_profile.target_profile.is_imbalanced
            or min(ratios) < self._settings.imbalanced_minority_ratio_threshold
        ):
            return (
                "Primary metric 'accuracy' is paired with an imbalanced target; "
                "inspect F1, recall, and ROC-AUC alongside accuracy"
            )
        return None

    def evaluate_predictions(
        self,
        *,
        y_true: pd.Series | np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray | None,
        y_score: np.ndarray | None,
        classes: np.ndarray | None,
        task_type: PipelineTaskType,
        primary_metric: str,
    ) -> MetricScoreSet:
        """Validate predictions and compute task-appropriate classification/regression metrics."""
        y_true_arr = np.asarray(y_true)
        y_pred_arr = np.asarray(y_pred)
        if y_pred_arr.shape[0] != y_true_arr.shape[0]:
            raise TrainingError(
                make_training_error(
                    TrainingErrorCode.INVALID_PREDICTIONS,
                    "Prediction length does not match ground-truth target length",
                    category=ErrorCategory.EXECUTION,
                )
            )
        if pd.isna(y_pred_arr).any():
            raise TrainingError(
                make_training_error(
                    TrainingErrorCode.INVALID_PREDICTIONS,
                    "Model produced missing/NaN predictions",
                    category=ErrorCategory.EXECUTION,
                )
            )

        metrics: dict[str, float | None] = {}
        unavailable: dict[str, str] = {}

        if task_type == PipelineTaskType.REGRESSION:
            try:
                yt = y_true_arr.astype(float)
                yp = y_pred_arr.astype(float)
            except (TypeError, ValueError) as exc:
                raise TrainingError(
                    make_training_error(
                        TrainingErrorCode.INVALID_PREDICTIONS,
                        "Regression predictions could not be converted to finite floats",
                        category=ErrorCategory.EXECUTION,
                    )
                ) from exc
            if not np.isfinite(yp).all():
                raise TrainingError(
                    make_training_error(
                        TrainingErrorCode.INVALID_PREDICTIONS,
                        "Regression model produced non-finite (NaN/Inf) predictions",
                        category=ErrorCategory.EXECUTION,
                    )
                )
            mae = float(mean_absolute_error(yt, yp))
            mse = float(mean_squared_error(yt, yp))
            metrics["mae"] = _finite_float(mae)
            metrics["mse"] = _finite_float(mse)
            metrics["rmse"] = _finite_float(math.sqrt(max(0.0, mse)))
            metrics["r2"] = _finite_float(r2_score(yt, yp))
            try:
                metrics["mape"] = _finite_float(mean_absolute_percentage_error(yt, yp))
            except Exception as exc:
                metrics["mape"] = None
                unavailable["mape"] = f"MAPE unavailable: {type(exc).__name__}"
        else:
            avg_mode = (
                "binary" if task_type == PipelineTaskType.BINARY_CLASSIFICATION else "macro"
            )
            pos_label: Any = 1
            if task_type == PipelineTaskType.BINARY_CLASSIFICATION:
                uniq = np.unique(y_true_arr)
                if 1 not in uniq and len(uniq) > 0:
                    pos_label = sorted(uniq.tolist())[-1]
            try:
                metrics["accuracy"] = _finite_float(accuracy_score(y_true_arr, y_pred_arr))
                kwargs: dict[str, Any] = {"average": avg_mode, "zero_division": 0}
                if avg_mode == "binary":
                    kwargs["pos_label"] = pos_label
                metrics["precision"] = _finite_float(
                    precision_score(y_true_arr, y_pred_arr, **kwargs)
                )
                metrics["recall"] = _finite_float(recall_score(y_true_arr, y_pred_arr, **kwargs))
                metrics["f1"] = _finite_float(f1_score(y_true_arr, y_pred_arr, **kwargs))
                metrics["f1_macro"] = _finite_float(
                    f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
                )
                metrics["f1_weighted"] = _finite_float(
                    f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)
                )
            except Exception as exc:
                raise TrainingError(
                    make_training_error(
                        TrainingErrorCode.METRIC_FAILED,
                        f"Classification metric evaluation failed: {type(exc).__name__}",
                        category=ErrorCategory.EXECUTION,
                    )
                ) from exc

            # ROC-AUC and log-loss using probabilities or decision scores.
            if y_proba is not None:
                if not np.isfinite(y_proba).all():
                    raise TrainingError(
                        make_training_error(
                            TrainingErrorCode.INVALID_PREDICTIONS,
                            "Model predict_proba produced non-finite values",
                            category=ErrorCategory.EXECUTION,
                        )
                    )
                try:
                    if task_type == PipelineTaskType.BINARY_CLASSIFICATION:
                        col_idx = 1 if y_proba.shape[1] > 1 else 0
                        if classes is not None and pos_label in classes:
                            col_idx = int(np.where(classes == pos_label)[0][0])
                        metrics["roc_auc"] = _finite_float(
                            roc_auc_score(y_true_arr, y_proba[:, col_idx])
                        )
                    else:
                        metrics["roc_auc"] = _finite_float(
                            roc_auc_score(
                                y_true_arr, y_proba, multi_class="ovr", labels=classes
                            )
                        )
                except Exception as exc:
                    metrics["roc_auc"] = None
                    unavailable["roc_auc"] = f"ROC-AUC unavailable: {type(exc).__name__}"

                try:
                    metrics["log_loss"] = _finite_float(
                        log_loss(y_true_arr, y_proba, labels=classes)
                    )
                except Exception as exc:
                    metrics["log_loss"] = None
                    unavailable["log_loss"] = f"log_loss unavailable: {type(exc).__name__}"
            elif y_score is not None and task_type == PipelineTaskType.BINARY_CLASSIFICATION:
                if not np.isfinite(y_score).all():
                    raise TrainingError(
                        make_training_error(
                            TrainingErrorCode.INVALID_PREDICTIONS,
                            "Model decision_function produced non-finite values",
                            category=ErrorCategory.EXECUTION,
                        )
                    )
                try:
                    metrics["roc_auc"] = _finite_float(roc_auc_score(y_true_arr, y_score))
                except Exception as exc:
                    metrics["roc_auc"] = None
                    unavailable["roc_auc"] = f"ROC-AUC unavailable: {type(exc).__name__}"
                metrics["log_loss"] = None
                unavailable["log_loss"] = "Estimator does not expose predict_proba"
            else:
                metrics["roc_auc"] = None
                metrics["log_loss"] = None
                unavailable["roc_auc"] = "Estimator does not expose probability or score outputs"
                unavailable["log_loss"] = "Estimator does not expose predict_proba"

        primary_val = metrics.get(primary_metric)
        if primary_val is None:
            reason = unavailable.get(primary_metric, f"Primary metric '{primary_metric}' is None")
            raise TrainingError(
                make_training_error(
                    TrainingErrorCode.METRIC_FAILED,
                    reason,
                    category=ErrorCategory.EXECUTION,
                    details={"primary_metric": primary_metric},
                )
            )
        return MetricScoreSet(
            primary_metric_name=primary_metric,
            primary_score=primary_val,
            metrics=metrics,
            unavailable_metrics=unavailable,
        )

    def aggregate_fold_results(
        self,
        fold_results: tuple[FoldResult, ...],
        *,
        primary_metric: str,
        task_type: PipelineTaskType,
        total_duration_seconds: float,
        convergence_warnings: tuple[str, ...] = (),
        extra_warnings: tuple[str, ...] = (),
        is_baseline: bool = False,
        baseline_reference_score: float | None = None,
    ) -> tuple[MetricScoreSet, MetricScoreSet, TrainingDiagnostics]:
        """Aggregate train & validation metrics across folds and compute diagnostics."""
        train_keys = list(fold_results[0].train_metrics.metrics.keys())
        val_keys = list(fold_results[0].val_metrics.metrics.keys())

        def _agg(sets: list[MetricScoreSet], keys: list[str]) -> MetricScoreSet:
            agg_map: dict[str, float | None] = {}
            unavail: dict[str, str] = {}
            for k in keys:
                vals = [s.metrics.get(k) for s in sets if s.metrics.get(k) is not None]
                if vals:
                    agg_map[k] = float(np.mean(vals))
                else:
                    agg_map[k] = None
                    for s in sets:
                        if k in s.unavailable_metrics:
                            unavail[k] = s.unavailable_metrics[k]
                            break
            return MetricScoreSet(
                primary_metric_name=primary_metric,
                primary_score=agg_map.get(primary_metric),
                metrics=agg_map,
                unavailable_metrics=unavail,
            )

        train_agg = _agg([f.train_metrics for f in fold_results], train_keys)
        val_agg = _agg([f.val_metrics for f in fold_results], val_keys)

        train_scores = [
            f.train_metrics.primary_score
            for f in fold_results
            if f.train_metrics.primary_score is not None
        ]
        val_scores = [
            f.val_metrics.primary_score
            for f in fold_results
            if f.val_metrics.primary_score is not None
        ]
        train_mean = float(np.mean(train_scores)) if train_scores else None
        val_mean = float(np.mean(val_scores)) if val_scores else None
        val_std = float(np.std(val_scores)) if len(val_scores) > 1 else 0.0

        direction = get_metric_direction(primary_metric)
        overfit_gap: float | None = None
        overfit_warning = False
        if train_mean is not None and val_mean is not None:
            overfit_gap = (
                train_mean - val_mean
                if direction == MetricDirection.MAXIMIZE
                else val_mean - train_mean
            )
            overfit_warning = overfit_gap > self._settings.overfit_gap_warning_threshold

        # Poor predictive performance detection (distinct from execution failure).
        poor_perf = False
        poor_reason: str | None = None
        if val_mean is not None and not is_baseline:
            if task_type == PipelineTaskType.REGRESSION:
                r2_val = val_agg.metrics.get("r2")
                if (
                    r2_val is not None
                    and r2_val <= self._settings.poor_performance_regression_r2_threshold
                ):
                    poor_perf = True
                    poor_reason = (
                        f"Validation R2 ({r2_val:.4f}) <= "
                        f"{self._settings.poor_performance_regression_r2_threshold}"
                    )
            elif (
                direction == MetricDirection.MAXIMIZE
                and val_mean < self._settings.poor_performance_classification_threshold
            ):
                poor_perf = True
                poor_reason = (
                    f"Validation {primary_metric} ({val_mean:.4f}) < "
                    f"{self._settings.poor_performance_classification_threshold}"
                )
            if (
                not poor_perf
                and baseline_reference_score is not None
                and (
                    (
                        direction == MetricDirection.MAXIMIZE
                        and val_mean < baseline_reference_score - 0.15
                    )
                    or (
                        direction == MetricDirection.MINIMIZE
                        and val_mean > baseline_reference_score * 1.5
                    )
                )
            ):
                poor_perf = True
                poor_reason = (
                    f"Validation {primary_metric} ({val_mean:.4f}) substantially worse than "
                    f"baseline ({baseline_reference_score:.4f})"
                )

        all_warnings = list(extra_warnings)
        if overfit_warning and overfit_gap is not None:
            all_warnings.append(
                f"Potential overfitting detected (train-val gap={overfit_gap:.4f} > "
                f"{self._settings.overfit_gap_warning_threshold})"
            )

        diagnostics = TrainingDiagnostics(
            train_primary_mean=train_mean,
            val_primary_mean=val_mean,
            val_primary_std=val_std,
            overfit_gap=overfit_gap,
            overfit_warning=overfit_warning,
            convergence_warnings=convergence_warnings,
            warnings=tuple(all_warnings),
            invalid_prediction_detected=False,
            duration_seconds=total_duration_seconds,
            poor_performance=poor_perf,
            poor_performance_reason=poor_reason,
        )
        return train_agg, val_agg, diagnostics
