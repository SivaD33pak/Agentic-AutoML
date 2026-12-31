"""Tests for S2.1 — Run Summary & Contextual Metric Views (XIV-136)."""

from __future__ import annotations

import pytest

from agentic_automl.contracts import DatasetReference
from agentic_automl.evaluation import ModelSelector, SelectionPolicy
from agentic_automl.pipelines import PipelineTaskType
from agentic_automl.training import (
    FoldResult,
    MetricDirection,
    MetricIdentity,
    MetricScoreSet,
    PartitionLabel,
    SplitStrategyKind,
    TrainingDiagnostics,
    TrainingJobStatus,
    TrainingResult,
)
from agentic_automl.ui import build_results_dashboard


def _ds_ref() -> DatasetReference:
    return DatasetReference(
        dataset_id="ds_s21_001",
        dataset_version="v1",
        fingerprint_sha256="a" * 64,
        row_count=100,
        column_count=5,
    )


@pytest.mark.unit
def test_s2_1_metric_provenance_partition_labels_and_missing_never_zero() -> None:
    ds_ref = _ds_ref()
    split_id = "b" * 64
    cfg_hash = "c" * 64
    tr = TrainingResult(
        run_id="run_s21_001",
        experiment_id="exp_s21_001",
        candidate_id="cand_s21_a",
        correlation_id="corr_s21_001",
        status=TrainingJobStatus.SUCCEEDED,
        dataset_reference=ds_ref,
        target_column="target",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        pipeline_spec_version="1.0",
        registry_version="p1-1.0",
        pipeline_config_hash=cfg_hash,
        estimator_id="clf_logistic_regression",
        metric_identity=MetricIdentity(
            metric_name="f1",
            direction=MetricDirection.MAXIMIZE,
            task_type=PipelineTaskType.BINARY_CLASSIFICATION,
            validation_protocol=SplitStrategyKind.STRATIFIED_KFOLD,
            split_id=split_id,
            dataset_version="v1",
            pipeline_config_hash=cfg_hash,
            partition_label=PartitionLabel.VALIDATION,
        ),
        train_metrics=MetricScoreSet(
            primary_metric_name="f1",
            primary_score=0.9123,
            metrics={"f1": 0.9123},
        ),
        validation_metrics=MetricScoreSet(
            primary_metric_name="f1",
            primary_score=0.8456,
            metrics={"f1": 0.8456, "roc_auc": None},
            unavailable_metrics={"roc_auc": "predict_proba unavailable"},
        ),
        fold_results=(
            FoldResult(
                fold_index=0,
                train_rows=60,
                val_rows=20,
                train_metrics=MetricScoreSet(
                    primary_metric_name="f1", primary_score=0.90, metrics={"f1": 0.90}
                ),
                val_metrics=MetricScoreSet(
                    primary_metric_name="f1", primary_score=0.85, metrics={"f1": 0.85}
                ),
                duration_seconds=0.05,
            ),
        ),
        diagnostics=TrainingDiagnostics(),
        random_seed=42,
        same_pipeline_object_verified=True,
        duration_seconds=0.2,
    )
    sel = ModelSelector().compare_and_select(
        run_id="run_s21_001",
        correlation_id="corr_s21_001",
        dataset_reference=ds_ref,
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        policy=SelectionPolicy(primary_metric="f1", direction=MetricDirection.MAXIMIZE),
        training_results=[tr],
    )

    view = build_results_dashboard(
        run_id="run_s21_001",
        training_results=[tr],
        selection_record=sel,
    )

    assert view.run_summary.selected_candidate_id == "cand_s21_a"
    assert view.model_performance.final_test_authorized is False
    assert view.model_performance.final_test_metrics == ()
    assert len(view.model_performance.training_metrics) == 1
    assert view.model_performance.training_metrics[0].partition_label == "training"

    by_name = {m.metric_name: m for m in view.model_performance.dev_validation_metrics}
    assert by_name["f1"].value == pytest.approx(0.8456)
    assert by_name["f1"].evaluation_protocol == "stratified_kfold"
    assert by_name["f1"].split_identity == split_id
    assert by_name["f1"].partition_label == "validation"
    assert by_name["f1"].source_candidate_id == "cand_s21_a"

    # Unavailable metric MUST NOT become 0.0
    assert by_name["roc_auc"].available is False
    assert by_name["roc_auc"].value is None
    assert by_name["roc_auc"].formatted_value == "Unavailable"
    assert by_name["roc_auc"].unavailable_reason == "predict_proba unavailable"
