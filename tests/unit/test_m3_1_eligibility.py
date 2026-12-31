"""Tests for M3.1 — Experiment Evidence Intake & Eligibility Validation (XIV-100)."""

from __future__ import annotations

import pytest

from agentic_automl.contracts import DatasetReference, ErrorCategory
from agentic_automl.evaluation import (
    AssessmentStage,
    DiagnosticStatus,
    EligibilityChecker,
    EligibilityStatus,
    EvidenceCollector,
    PartitionKind,
    ReliabilityAssessmentResult,
    ReliabilityPolicyMode,
    SelectionError,
    SelectionErrorCode,
    SelectionPolicy,
)
from agentic_automl.pipelines import PipelineTaskType
from agentic_automl.training import (
    MetricDirection,
    MetricIdentity,
    MetricScoreSet,
    PartitionLabel,
    SplitStrategyKind,
    TrainingJobStatus,
    TrainingResult,
    make_training_error,
)
from agentic_automl.training.schemas import TrainingErrorCode


def _ds(ver: str = "v1") -> DatasetReference:
    return DatasetReference(
        dataset_id="ds_m3",
        dataset_version=ver,
        fingerprint_sha256="a" * 64,
        row_count=100,
        column_count=4,
    )


def _tr(
    cand_id: str,
    score: float | None = 0.85,
    *,
    metric: str = "f1",
    split_id: str = "b" * 64,
    ds: DatasetReference | None = None,
    status: TrainingJobStatus = TrainingJobStatus.SUCCEEDED,
) -> TrainingResult:
    dref = ds or _ds()
    mi = (
        MetricIdentity(
            metric_name=metric,
            direction=MetricDirection.MAXIMIZE,
            averaging="binary",
            multiclass_mode="none",
            task_type=PipelineTaskType.BINARY_CLASSIFICATION,
            validation_protocol=SplitStrategyKind.STRATIFIED_KFOLD,
            split_id=split_id,
            dataset_version=dref.dataset_version,
            pipeline_config_hash="c" * 64,
            partition_label=PartitionLabel.VALIDATION,
        )
        if score is not None
        else None
    )
    vm = (
        MetricScoreSet(primary_metric_name=metric, primary_score=score, metrics={metric: score})
        if score is not None
        else None
    )
    err = (
        None
        if status in {TrainingJobStatus.SUCCEEDED, TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE}
        else make_training_error(
            TrainingErrorCode.FIT_FAILED, "fit failed", category=ErrorCategory.EXECUTION
        )
    )
    return TrainingResult(
        run_id="run_m3",
        experiment_id="exp_m3",
        candidate_id=cand_id,
        correlation_id="corr_m3",
        status=status,
        dataset_reference=dref,
        target_column="y",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        pipeline_spec_version="1.0",
        registry_version="p1-1.0",
        pipeline_config_hash="c" * 64,
        estimator_id="clf_random_forest",
        metric_identity=mi,
        validation_metrics=vm,
        random_seed=42,
        duration_seconds=1.2,
        error=err,
    )


def test_eligibility_checks_protocol_mismatch_failed_and_incomplete() -> None:
    ds = _ds("v1")
    c_ok = _tr("cand_ok", 0.90)
    c_bad_split = _tr("cand_split", 0.95, split_id="d" * 64)
    c_bad_ver = _tr("cand_ver", 0.92, ds=_ds("v2"))
    c_failed = _tr("cand_fail", None, status=TrainingJobStatus.FIT_FAILED)

    collector = EvidenceCollector()
    records = collector.collect(training_results=[c_ok, c_bad_split, c_bad_ver, c_failed])
    policy = SelectionPolicy(primary_metric="f1", direction=MetricDirection.MAXIMIZE)
    eligible, decisions = EligibilityChecker().check(
        records,
        policy=policy,
        expected_dataset_reference=ds,
        expected_task_type=PipelineTaskType.BINARY_CLASSIFICATION,
    )
    assert [c.candidate_id for c in eligible] == ["cand_ok"]
    dec_map = {d.candidate_id: d.status for d in decisions}
    assert dec_map["cand_ok"] == EligibilityStatus.ELIGIBLE
    assert dec_map["cand_split"] == EligibilityStatus.INELIGIBLE
    assert dec_map["cand_ver"] == EligibilityStatus.INELIGIBLE
    assert dec_map["cand_fail"] == EligibilityStatus.INELIGIBLE


def test_collector_rejects_post_selection_reliability_for_eligibility() -> None:
    ds = _ds()
    post_rel = ReliabilityAssessmentResult(
        assessment_id="rel_post",
        run_id="run_m3",
        candidate_id="cand_ok",
        correlation_id="corr_m3",
        dataset_reference=ds,
        pipeline_config_hash="c" * 64,
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        primary_metric="f1",
        stage=AssessmentStage.POST_SELECTION,
        partition_used=PartitionKind.DEVELOPMENT_VALIDATION,
        overall_status=DiagnosticStatus.PASSED,
    )
    with pytest.raises(SelectionError) as exc_info:
        EvidenceCollector().collect(
            training_results=[_tr("cand_ok", 0.90)],
            pre_selection_reliability=[post_rel],
        )
    assert exc_info.value.error_info.code == SelectionErrorCode.INVALID_RELIABILITY_STAGE.value


def test_incomplete_reliability_flagged_when_policy_requires_it() -> None:
    ds = _ds()
    records = EvidenceCollector().collect(training_results=[_tr("cand_ok", 0.90)])
    policy = SelectionPolicy(
        primary_metric="f1",
        direction=MetricDirection.MAXIMIZE,
        reliability_mode=ReliabilityPolicyMode.REQUIRED_NON_FAIL,
    )
    eligible, decisions = EligibilityChecker().check(
        records,
        policy=policy,
        expected_dataset_reference=ds,
        expected_task_type=PipelineTaskType.BINARY_CLASSIFICATION,
    )
    assert eligible == ()
    assert decisions[0].status == EligibilityStatus.INCOMPLETE
