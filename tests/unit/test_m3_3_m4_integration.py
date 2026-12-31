"""Tests for M3.3 — M4 Pre-Selection Reliability Integration & Rationale (XIV-102)."""

from __future__ import annotations

from agentic_automl.contracts import DatasetReference
from agentic_automl.evaluation import (
    AssessmentStage,
    DiagnosticStatus,
    ModelSelector,
    PartitionKind,
    ReliabilityAssessmentResult,
    ReliabilityPolicyMode,
    SelectionOutcomeStatus,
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
)


def test_m4_required_non_fail_excludes_failed_reliability_but_m3_retains_authority() -> None:
    ds = DatasetReference(
        dataset_id="ds_m3_3",
        dataset_version="v1",
        fingerprint_sha256="a" * 64,
        row_count=100,
        column_count=4,
    )
    mi = MetricIdentity(
        metric_name="f1",
        direction=MetricDirection.MAXIMIZE,
        averaging="binary",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        validation_protocol=SplitStrategyKind.STRATIFIED_KFOLD,
        split_id="b" * 64,
        dataset_version="v1",
        pipeline_config_hash="c" * 64,
        partition_label=PartitionLabel.VALIDATION,
    )
    tr_top = TrainingResult(
        run_id="run_m3_3",
        experiment_id="exp_1",
        candidate_id="cand_fragile",
        correlation_id="corr_m3_3",
        status=TrainingJobStatus.SUCCEEDED,
        dataset_reference=ds,
        target_column="y",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        pipeline_spec_version="1.0",
        registry_version="p1-1.0",
        pipeline_config_hash="c" * 64,
        estimator_id="clf_decision_tree",
        metric_identity=mi,
        validation_metrics=MetricScoreSet(
            primary_metric_name="f1", primary_score=0.92, metrics={"f1": 0.92}
        ),
        random_seed=42,
        duration_seconds=0.5,
    )
    tr_robust = tr_top.model_copy(
        update={
            "candidate_id": "cand_robust",
            "experiment_id": "exp_2",
            "validation_metrics": MetricScoreSet(
                primary_metric_name="f1", primary_score=0.88, metrics={"f1": 0.88}
            ),
        }
    )
    rel_fail = ReliabilityAssessmentResult(
        assessment_id="rel_1",
        run_id="run_m3_3",
        candidate_id="cand_fragile",
        correlation_id="corr_m3_3",
        dataset_reference=ds,
        pipeline_config_hash="c" * 64,
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        primary_metric="f1",
        stage=AssessmentStage.PRE_SELECTION,
        partition_used=PartitionKind.DEVELOPMENT_VALIDATION,
        overall_status=DiagnosticStatus.FAILED,
    )
    rel_pass = rel_fail.model_copy(
        update={
            "assessment_id": "rel_2",
            "candidate_id": "cand_robust",
            "overall_status": DiagnosticStatus.PASSED,
        }
    )

    selector = ModelSelector()
    # Under REQUIRED_NON_FAIL, cand_fragile is excluded by M3 eligibility checker.
    sel = selector.compare_and_select(
        run_id="run_m3_3",
        correlation_id="corr_m3_3",
        dataset_reference=ds,
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        policy=SelectionPolicy(
            primary_metric="f1",
            direction=MetricDirection.MAXIMIZE,
            reliability_mode=ReliabilityPolicyMode.REQUIRED_NON_FAIL,
        ),
        training_results=[tr_top, tr_robust],
        pre_selection_reliability=[rel_fail, rel_pass],
    )
    assert sel.outcome_status == SelectionOutcomeStatus.SELECTED
    assert sel.selected_candidate_id == "cand_robust"
    assert "M3 retained sole selection authority" in sel.selection_rationale

    # Under ADVISORY, M3 still selects highest primary metric (cand_fragile).
    sel_adv = selector.compare_and_select(
        run_id="run_m3_3",
        correlation_id="corr_m3_3",
        dataset_reference=ds,
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        policy=SelectionPolicy(
            primary_metric="f1",
            direction=MetricDirection.MAXIMIZE,
            reliability_mode=ReliabilityPolicyMode.ADVISORY,
        ),
        training_results=[tr_top, tr_robust],
        pre_selection_reliability=[rel_fail, rel_pass],
    )
    assert sel_adv.selected_candidate_id == "cand_fragile"
