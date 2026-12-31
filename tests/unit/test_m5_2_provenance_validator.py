"""Tests for M5.2 — Provenance & Evidence Consistency Validation (XIV-111)."""

from __future__ import annotations

from agentic_automl.contracts import DatasetReference
from agentic_automl.evaluation import ModelSelector, SelectionPolicy
from agentic_automl.pipelines import PipelineTaskType
from agentic_automl.reporting import (
    EvidenceValidator,
    ReportBuilder,
    ReportConsistencyChecker,
    ResultCollector,
)
from agentic_automl.training import (
    FinalTestEvaluationResult,
    MetricDirection,
    MetricIdentity,
    MetricScoreSet,
    PartitionLabel,
    SplitStrategyKind,
    TrainingJobStatus,
    TrainingResult,
)


def _ds(ver: str = "v1") -> DatasetReference:
    return DatasetReference(
        dataset_id="ds_m5_2",
        dataset_version=ver,
        fingerprint_sha256="a" * 64,
        row_count=80,
        column_count=4,
    )


def _tr(cand_id: str, ds: DatasetReference, config_hash: str) -> TrainingResult:
    return TrainingResult(
        run_id="run_m5_2",
        experiment_id="exp_m5_2",
        candidate_id=cand_id,
        correlation_id="corr_m5_2",
        status=TrainingJobStatus.SUCCEEDED,
        dataset_reference=ds,
        target_column="y",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        pipeline_spec_version="1.0",
        registry_version="p1-1.0",
        pipeline_config_hash=config_hash,
        estimator_id="clf_random_forest",
        metric_identity=MetricIdentity(
            metric_name="f1",
            direction=MetricDirection.MAXIMIZE,
            averaging="binary",
            task_type=PipelineTaskType.BINARY_CLASSIFICATION,
            validation_protocol=SplitStrategyKind.STRATIFIED_KFOLD,
            split_id="b" * 64,
            dataset_version=ds.dataset_version,
            pipeline_config_hash=config_hash,
            partition_label=PartitionLabel.VALIDATION,
        ),
        validation_metrics=MetricScoreSet(
            primary_metric_name="f1", primary_score=0.88, metrics={"f1": 0.88}
        ),
        random_seed=42,
        duration_seconds=0.8,
    )


def test_validator_detects_mismatched_dataset_auth_and_tampered_report() -> None:
    ds1 = _ds("v1")
    ds2 = _ds("v2")
    tr1 = _tr("cand_1", ds1, "c" * 64)
    sel = ModelSelector().compare_and_select(
        run_id="run_m5_2",
        correlation_id="corr_m5_2",
        dataset_reference=ds1,
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        policy=SelectionPolicy(primary_metric="f1", direction=MetricDirection.MAXIMIZE),
        training_results=[tr1],
    )
    assert sel.final_test_authorization is not None

    # Final-test result with mismatched authorization_id and dataset version v2.
    bad_ft = FinalTestEvaluationResult(
        run_id="run_m5_2",
        experiment_id="exp_m5_2",
        candidate_id="cand_1",
        selection_record_id=sel.selection_record_id,
        authorization_id="auth_wrong",
        dataset_reference=ds2,
        pipeline_config_hash="c" * 64,
        metric_identity=MetricIdentity(
            metric_name="f1",
            direction=MetricDirection.MAXIMIZE,
            averaging="binary",
            task_type=PipelineTaskType.BINARY_CLASSIFICATION,
            validation_protocol=SplitStrategyKind.STRATIFIED_KFOLD,
            split_id="b" * 64,
            dataset_version="v2",
            pipeline_config_hash="c" * 64,
            partition_label=PartitionLabel.FINAL_TEST,
        ),
        test_metrics=MetricScoreSet(
            primary_metric_name="f1", primary_score=0.86, metrics={"f1": 0.86}
        ),
        test_rows=16,
        train_dev_rows=64,
        status=TrainingJobStatus.SUCCEEDED,
    )
    bundle = ResultCollector().collect(
        run_id="run_m5_2",
        correlation_id="corr_m5_2",
        training_results=[tr1],
        selection_record=sel,
        final_test_result=bad_ft,
    )
    res = EvidenceValidator().validate(bundle)
    assert res.passed is False
    codes = {i.code for i in res.issues}
    assert "M5.DATASET_PROVENANCE_MISMATCH" in codes
    assert "M5.FINAL_TEST_AUTH_MISMATCH" in codes

    # Consistent bundle passes, then tampering triggers ReportConsistencyChecker failure.
    good_ft = bad_ft.model_copy(
        update={
            "dataset_reference": ds1,
            "authorization_id": sel.final_test_authorization.authorization_id,
            "metric_identity": bad_ft.metric_identity.model_copy(
                update={"dataset_version": "v1"}
            ),
        }
    )
    good_bundle = ResultCollector().collect(
        run_id="run_m5_2",
        correlation_id="corr_m5_2",
        training_results=[tr1],
        selection_record=sel,
        final_test_result=good_ft,
    )
    good_val = EvidenceValidator().validate(good_bundle)
    assert good_val.passed is True

    rep = ReportBuilder().build(good_bundle, consistency_check=good_val)
    tampered = rep.model_copy(
        update={
            "final_model_performance": {
                **(rep.final_model_performance or {}),
                "primary_score": 0.99,
            }
        }
    )
    tamper_check = ReportConsistencyChecker().check(tampered, good_bundle)
    assert tamper_check.passed is False
    assert any(i.code == "M5.REPORT_FINAL_METRIC_MISMATCH" for i in tamper_check.issues)
