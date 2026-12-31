"""Tests for M3.2 — Deterministic Comparison & Selection Policy (XIV-101)."""

from __future__ import annotations

from agentic_automl.contracts import DatasetReference
from agentic_automl.evaluation import (
    ModelSelector,
    SelectionOutcomeStatus,
    SelectionPolicy,
    TieBreakerRule,
)
from agentic_automl.pipelines import PipelineTaskType
from agentic_automl.training import (
    MetricDirection,
    MetricIdentity,
    MetricScoreSet,
    PartitionLabel,
    SplitStrategyKind,
    TrainingDiagnostics,
    TrainingJobStatus,
    TrainingResult,
)


def _ds() -> DatasetReference:
    return DatasetReference(
        dataset_id="ds_m3_2",
        dataset_version="v1",
        fingerprint_sha256="a" * 64,
        row_count=100,
        column_count=4,
    )


def _cand(
    cid: str,
    score: float,
    *,
    metric: str = "rmse",
    direction: MetricDirection = MetricDirection.MINIMIZE,
    cv_std: float = 0.05,
    duration: float = 1.0,
) -> TrainingResult:
    ds = _ds()
    return TrainingResult(
        run_id="run_m3_2",
        experiment_id="exp_m3_2",
        candidate_id=cid,
        correlation_id="corr_m3_2",
        status=TrainingJobStatus.SUCCEEDED,
        dataset_reference=ds,
        target_column="y",
        task_type=PipelineTaskType.REGRESSION,
        pipeline_spec_version="1.0",
        registry_version="p1-1.0",
        pipeline_config_hash="c" * 64,
        estimator_id="reg_ridge",
        metric_identity=MetricIdentity(
            metric_name=metric,
            direction=direction,
            task_type=PipelineTaskType.REGRESSION,
            validation_protocol=SplitStrategyKind.KFOLD,
            split_id="b" * 64,
            dataset_version="v1",
            pipeline_config_hash="c" * 64,
            partition_label=PartitionLabel.VALIDATION,
        ),
        validation_metrics=MetricScoreSet(
            primary_metric_name=metric, primary_score=score, metrics={metric: score}
        ),
        diagnostics=TrainingDiagnostics(val_primary_std=cv_std, duration_seconds=duration),
        random_seed=42,
        duration_seconds=duration,
    )


def test_primary_metric_minimize_ranking_and_tie_breakers() -> None:
    ds = _ds()
    selector = ModelSelector()
    policy = SelectionPolicy(
        primary_metric="rmse",
        direction=MetricDirection.MINIMIZE,
        tie_epsilon=1e-6,
    )
    res = selector.compare_and_select(
        run_id="run_m3_2",
        correlation_id="corr_m3_2",
        dataset_reference=ds,
        task_type=PipelineTaskType.REGRESSION,
        policy=policy,
        training_results=[_cand("c_high", 0.50), _cand("c_best", 0.25)],
    )
    assert res.outcome_status == SelectionOutcomeStatus.SELECTED
    assert res.selected_candidate_id == "c_best"
    assert res.comparison_table[0].rank == 1

    # Tied primary scores resolved via LOWER_CV_STD tie-breaker.
    res_tie = selector.compare_and_select(
        run_id="run_m3_2",
        correlation_id="corr_m3_2",
        dataset_reference=ds,
        task_type=PipelineTaskType.REGRESSION,
        policy=policy,
        training_results=[
            _cand("c_noisy", 0.25, cv_std=0.20, duration=0.5),
            _cand("c_stable", 0.25, cv_std=0.02, duration=2.0),
        ],
    )
    assert res_tie.outcome_status == SelectionOutcomeStatus.SELECTED_WITH_TIE_BREAKER
    assert res_tie.tie_detected is True
    assert res_tie.tie_breaker_used == TieBreakerRule.LOWER_CV_STD
    assert res_tie.selected_candidate_id == "c_stable"

    # When policy requires non-tie, report INCONCLUSIVE with no authorization token.
    inc = selector.compare_and_select(
        run_id="run_m3_2",
        correlation_id="corr_m3_2",
        dataset_reference=ds,
        task_type=PipelineTaskType.REGRESSION,
        policy=policy.model_copy(update={"require_non_tie_for_selection": True}),
        training_results=[_cand("cand_1", 0.25), _cand("cand_2", 0.25)],
    )
    assert inc.outcome_status == SelectionOutcomeStatus.INCONCLUSIVE
    assert inc.selected_candidate_id is None
    assert inc.final_test_authorization is None
