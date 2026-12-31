"""Tests for S2.2 — Candidate Comparison & Protocol Segregation (XIV-137)."""

from __future__ import annotations

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import DatasetReference
from agentic_automl.evaluation import (
    ModelSelector,
    SelectionPolicy,
    TieBreakerRule,
)
from agentic_automl.memory import (
    EvaluationStage,
    ExperimentMetricRecord,
    ExperimentRepository,
    ExperimentRunRecord,
    MetricQualityFlag,
    SafeDatasetDescriptor,
)
from agentic_automl.pipelines import PipelineTaskType
from agentic_automl.training import (
    FinalTestEvaluationResult,
    MetricDirection,
    MetricIdentity,
    MetricScoreSet,
    PartitionLabel,
    SplitStrategyKind,
    TrainingDiagnostics,
    TrainingJobStatus,
    TrainingResult,
    compute_authorization_signature,
)
from agentic_automl.ui import build_results_dashboard


def _make_tr(
    cid: str,
    *,
    est: str,
    score: float,
    dur: float,
    status: TrainingJobStatus = TrainingJobStatus.SUCCEEDED,
) -> TrainingResult:
    ds_ref = DatasetReference(
        dataset_id="ds_s22",
        dataset_version="v1",
        fingerprint_sha256="d" * 64,
        row_count=80,
        column_count=4,
    )
    cfg = "e" * 64
    return TrainingResult(
        run_id="run_s22",
        experiment_id=f"exp_{cid}",
        candidate_id=cid,
        correlation_id="corr_s22",
        status=status,
        dataset_reference=ds_ref,
        target_column="y",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        pipeline_spec_version="1.0",
        registry_version="p1-1.0",
        pipeline_config_hash=cfg,
        estimator_id=est,
        metric_identity=MetricIdentity(
            metric_name="f1",
            direction=MetricDirection.MAXIMIZE,
            task_type=PipelineTaskType.BINARY_CLASSIFICATION,
            validation_protocol=SplitStrategyKind.STRATIFIED_HOLDOUT,
            split_id="f" * 64,
            dataset_version="v1",
            pipeline_config_hash=cfg,
            partition_label=PartitionLabel.VALIDATION,
        )
        if status == TrainingJobStatus.SUCCEEDED
        else None,
        validation_metrics=MetricScoreSet(
            primary_metric_name="f1", primary_score=score, metrics={"f1": score}
        )
        if status == TrainingJobStatus.SUCCEEDED
        else None,
        diagnostics=TrainingDiagnostics(duration_seconds=dur),
        random_seed=42,
        same_pipeline_object_verified=True,
        duration_seconds=dur,
        error=(
            None
            if status == TrainingJobStatus.SUCCEEDED
            else TrainingResult.model_fields  # unreachable below
        ),
    )


@pytest.mark.unit
def test_s2_2_preserves_m3_selection_segregates_ineligible_and_final_test() -> None:
    ds_ref = DatasetReference(
        dataset_id="ds_s22",
        dataset_version="v1",
        fingerprint_sha256="d" * 64,
        row_count=80,
        column_count=4,
    )
    # Exact tie on f1; tie-breaker selects cand_fast (lower duration)
    tr_slow = _make_tr("cand_slow", est="clf_random_forest", score=0.85, dur=2.0)
    tr_fast = _make_tr("cand_fast", est="clf_logistic_regression", score=0.85, dur=0.1)
    tr_wrong_proto = _make_tr("cand_wrong", est="clf_svc", score=0.99, dur=0.2).model_copy(
        update={
            "metric_identity": MetricIdentity(
                metric_name="accuracy",  # incompatible metric!
                direction=MetricDirection.MAXIMIZE,
                task_type=PipelineTaskType.BINARY_CLASSIFICATION,
                validation_protocol=SplitStrategyKind.STRATIFIED_HOLDOUT,
                split_id="f" * 64,
                dataset_version="v1",
                pipeline_config_hash="e" * 64,
                partition_label=PartitionLabel.VALIDATION,
            )
        }
    )

    sel = ModelSelector().compare_and_select(
        run_id="run_s22",
        correlation_id="corr_s22",
        dataset_reference=ds_ref,
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        policy=SelectionPolicy(primary_metric="f1", direction=MetricDirection.MAXIMIZE),
        training_results=[tr_slow, tr_fast, tr_wrong_proto],
    )
    assert sel.selected_candidate_id == "cand_fast"
    assert sel.tie_breaker_used == TieBreakerRule.LOWER_DURATION

    # Attach authorized final test ONLY for winner cand_fast
    ft_res = FinalTestEvaluationResult(
        run_id="run_s22",
        experiment_id="exp_cand_fast",
        candidate_id="cand_fast",
        selection_record_id=sel.selection_record_id,
        authorization_id=sel.final_test_authorization.authorization_id,  # type: ignore[union-attr]
        dataset_reference=ds_ref,
        pipeline_config_hash="e" * 64,
        metric_identity=MetricIdentity(
            metric_name="f1",
            direction=MetricDirection.MAXIMIZE,
            task_type=PipelineTaskType.BINARY_CLASSIFICATION,
            validation_protocol=SplitStrategyKind.STRATIFIED_HOLDOUT,
            split_id="f" * 64,
            dataset_version="v1",
            pipeline_config_hash="e" * 64,
            partition_label=PartitionLabel.FINAL_TEST,
        ),
        test_metrics=MetricScoreSet(
            primary_metric_name="f1", primary_score=0.83, metrics={"f1": 0.83}
        ),
        test_rows=20,
        train_dev_rows=60,
        status=TrainingJobStatus.SUCCEEDED,
    )
    sel_with_ft = sel.model_copy(
        update={"final_test_completed": True, "final_test_result": ft_res}
    )

    view = build_results_dashboard(
        run_id="run_s22",
        training_results=[tr_slow, tr_fast, tr_wrong_proto],
        selection_record=sel_with_ft,
    )
    cc = view.candidate_comparison
    assert cc.selected_candidate_id == "cand_fast"
    assert cc.tie_detected is True
    assert cc.tie_breaker_used == "lower_duration"
    # Only the 2 compatible candidates appear in comparable_candidates (not cand_wrong)
    assert [c.candidate_id for c in cc.comparable_candidates] == ["cand_fast", "cand_slow"]
    assert all(c.partition_label == "validation" for c in cc.comparable_candidates)
    # Incomparable candidate is segregated
    assert [x.candidate_id for x in cc.excluded_or_incomparable_candidates] == ["cand_wrong"]
    # Final test is strictly separated
    assert len(cc.final_test_winner_metrics) == 1
    assert cc.final_test_winner_metrics[0].partition_label == "final_test"
    assert cc.final_test_winner_metrics[0].source_candidate_id == "cand_fast"
    _ = compute_authorization_signature


@pytest.mark.unit
def test_s2_2_e1_lineage_segregates_incomparable_protocols_and_final_test(
    isolated_workspace: ManagedWorkspace,
) -> None:
    repo = ExperimentRepository(isolated_workspace)
    try:
        repo.create_run(
            ExperimentRunRecord(
                run_id="run_s22_e1",
                correlation_id="corr_s22_e1",
                request_id="req_s22_e1",
                task_type="binary_classification",
                objective_sanitized="Classify target",
                primary_metric="f1",
                validation_protocol="kfold",
                lifecycle_status="COMPLETED",
                selected_candidate_id="cand_a",
                dataset_descriptor=SafeDatasetDescriptor(
                    dataset_id="ds_e1",
                    dataset_version="v1",
                    fingerprint_sha256="a" * 64,
                    row_count=50,
                    column_count=3,
                    numerical_count=2,
                    categorical_count=0,
                ),
            )
        )
        repo.record_metric(
            ExperimentMetricRecord(
                metric_id="m_1",
                run_id="run_s22_e1",
                candidate_id="cand_a",
                dataset_id="ds_e1",
                dataset_version="v1",
                metric_name="f1",
                metric_value=0.80,
                direction="maximize",
                evaluation_stage=EvaluationStage.CROSS_VALIDATION,
                split_identity="split_1",
                evaluation_protocol="kfold",
                quality_flag=MetricQualityFlag.VALID,
                estimator_id="clf_logistic_regression",
            )
        )
        repo.record_metric(
            ExperimentMetricRecord(
                metric_id="m_2",
                run_id="run_s22_e1",
                candidate_id="cand_mismatch",
                dataset_id="ds_e1",
                dataset_version="v1",
                metric_name="f1",
                metric_value=0.95,
                direction="maximize",
                evaluation_stage=EvaluationStage.VALIDATION,
                split_identity="split_different",
                evaluation_protocol="holdout",
                quality_flag=MetricQualityFlag.VALID,
                estimator_id="clf_svc",
            )
        )
        repo.record_metric(
            ExperimentMetricRecord(
                metric_id="m_ft",
                run_id="run_s22_e1",
                candidate_id="cand_a",
                dataset_id="ds_e1",
                dataset_version="v1",
                metric_name="f1",
                metric_value=0.79,
                direction="maximize",
                evaluation_stage=EvaluationStage.FINAL_TEST,
                split_identity="split_1",
                evaluation_protocol="kfold",
                quality_flag=MetricQualityFlag.VALID,
                estimator_id="clf_logistic_regression",
            )
        )
        bundle = repo.get_run_lineage("run_s22_e1", include_final_test=True)
        view = build_results_dashboard(run_id="run_s22_e1", lineage_bundle=bundle)
        assert [c.candidate_id for c in view.candidate_comparison.comparable_candidates] == [
            "cand_a"
        ]
        assert [
            x.candidate_id for x in view.candidate_comparison.excluded_or_incomparable_candidates
        ] == ["cand_mismatch"]
        assert len(view.candidate_comparison.final_test_winner_metrics) == 1
        assert view.candidate_comparison.final_test_winner_metrics[0].value == pytest.approx(0.79)
    finally:
        repo.close()
