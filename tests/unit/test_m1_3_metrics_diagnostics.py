"""Tests for M1.3 — Metric Evaluation, Identity & Training Diagnostics (XIV-92)."""

from __future__ import annotations

import numpy as np
import pytest

from agentic_automl.pipelines import PipelineTaskType
from agentic_automl.training import (
    EvaluationService,
    FoldResult,
    MetricDirection,
    PartitionLabel,
    SplitStrategyKind,
    TrainingError,
    TrainingErrorCode,
    TrainingSettings,
    build_metric_identity,
    get_metric_direction,
    resolve_primary_metric,
)


def test_metric_identity_direction_and_user_precedence() -> None:
    assert resolve_primary_metric("roc_auc", PipelineTaskType.BINARY_CLASSIFICATION) == "roc_auc"
    assert resolve_primary_metric(None, PipelineTaskType.REGRESSION) == "rmse"
    assert get_metric_direction("rmse") == MetricDirection.MINIMIZE
    assert get_metric_direction("r2") == MetricDirection.MAXIMIZE
    assert get_metric_direction("log_loss") == MetricDirection.MINIMIZE
    assert get_metric_direction("f1") == MetricDirection.MAXIMIZE

    mi = build_metric_identity(
        metric_name="roc_auc",
        task_type=PipelineTaskType.MULTICLASS_CLASSIFICATION,
        validation_protocol=SplitStrategyKind.STRATIFIED_KFOLD,
        split_id="a" * 64,
        dataset_version="v1",
        pipeline_config_hash="b" * 64,
        partition_label=PartitionLabel.VALIDATION,
    )
    assert mi.multiclass_mode == "ovr"
    assert mi.partition_label == PartitionLabel.VALIDATION

    with pytest.raises(TrainingError) as exc_info:
        resolve_primary_metric("rmse", PipelineTaskType.BINARY_CLASSIFICATION)
    assert exc_info.value.error_info.code == TrainingErrorCode.INVALID_CONFIG.value


def test_invalid_predictions_and_unavailable_probabilities() -> None:
    ev = EvaluationService()
    y_true = np.array([0, 1, 0, 1, 0, 1])

    # NaN predictions rejected with INVALID_PREDICTIONS.
    with pytest.raises(TrainingError) as exc_info:
        ev.evaluate_predictions(
            y_true=np.array([1.0, 2.0, 3.0]),
            y_pred=np.array([1.0, np.nan, 3.0]),
            y_proba=None,
            y_score=None,
            classes=None,
            task_type=PipelineTaskType.REGRESSION,
            primary_metric="rmse",
        )
    assert exc_info.value.error_info.code == TrainingErrorCode.INVALID_PREDICTIONS.value

    # Classification without predict_proba records roc_auc & log_loss in unavailable_metrics.
    scores = ev.evaluate_predictions(
        y_true=y_true,
        y_pred=np.array([0, 1, 0, 1, 0, 0]),
        y_proba=None,
        y_score=None,
        classes=np.array([0, 1]),
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        primary_metric="f1",
    )
    assert scores.primary_score is not None
    assert "roc_auc" in scores.unavailable_metrics
    assert "log_loss" in scores.unavailable_metrics


def test_overfit_warning_and_poor_performance_distinction() -> None:
    ev = EvaluationService(
        TrainingSettings(
            overfit_gap_warning_threshold=0.10,
            poor_performance_classification_threshold=0.60,
        )
    )
    f0 = FoldResult(
        fold_index=0,
        train_rows=40,
        val_rows=10,
        train_metrics=ev.evaluate_predictions(
            y_true=np.array([0, 1, 0, 1]),
            y_pred=np.array([0, 1, 0, 1]),
            y_proba=None,
            y_score=None,
            classes=None,
            task_type=PipelineTaskType.BINARY_CLASSIFICATION,
            primary_metric="f1",
        ),
        val_metrics=ev.evaluate_predictions(
            y_true=np.array([0, 1, 0, 1]),
            y_pred=np.array([0, 0, 1, 0]),
            y_proba=None,
            y_score=None,
            classes=None,
            task_type=PipelineTaskType.BINARY_CLASSIFICATION,
            primary_metric="f1",
        ),
        duration_seconds=0.01,
    )
    _, _, diag = ev.aggregate_fold_results(
        (f0,),
        primary_metric="f1",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        total_duration_seconds=0.01,
    )
    assert diag.overfit_warning is True
    assert diag.poor_performance is True
    assert diag.poor_performance_reason is not None
