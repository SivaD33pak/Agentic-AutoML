"""Tests for E2.3 — Evidence-Qualified Knowledge Extraction & Contradictions (XIV-123)."""

from __future__ import annotations

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.memory import (
    EvaluationStage,
    EvidenceStrength,
    EvidenceType,
    ExperienceQuery,
    ExperienceRetriever,
    ExperimentFailureRecord,
    ExperimentMetricRecord,
    ExperimentRepository,
    ExperimentRunRecord,
    ExperimentTrialRecord,
    FailureCategory,
    KnowledgeCategory,
    MeasuredResourceRecord,
    SafeDatasetDescriptor,
)


def _desc(ds_id: str) -> SafeDatasetDescriptor:
    return SafeDatasetDescriptor(
        dataset_id=ds_id,
        dataset_version="v1",
        fingerprint_sha256="4" * 64,
        row_count=200,
        column_count=6,
        numerical_count=5,
        categorical_count=0,
    )


@pytest.mark.unit
def test_extracts_observations_patterns_contradictions_and_hypotheses(
    isolated_workspace: ManagedWorkspace,
) -> None:
    repo = ExperimentRepository(isolated_workspace)
    try:
        # Two successful runs for clf_random_forest -> RECURRING_PATTERN (STRONG)
        # One success + one failure for clf_logistic_regression -> CONTRADICTORY_OUTCOME
        for idx, rid in enumerate(("run_k1", "run_k2"), start=1):
            repo.create_run(
                ExperimentRunRecord(
                    run_id=rid,
                    correlation_id=f"corr_{idx}",
                    request_id=f"req_{idx}",
                    task_type="binary_classification",
                    objective_sanitized="Goal",
                    primary_metric="f1",
                    validation_protocol="stratified_kfold",
                    lifecycle_status="COMPLETED",
                    dataset_descriptor=_desc(f"ds_{idx}"),
                )
            )
            repo.record_trial(
                ExperimentTrialRecord(
                    trial_record_id=f"trl_rf_{idx}",
                    run_id=rid,
                    experiment_id=f"exp_rf_{idx}",
                    candidate_id="cand_01",
                    estimator_id="clf_random_forest",
                    preprocessing_steps=("num_imputer_median",),
                    status="succeeded",
                )
            )
            repo.record_metric(
                ExperimentMetricRecord(
                    metric_id=f"met_rf_{idx}",
                    run_id=rid,
                    trial_id=f"trl_rf_{idx}",
                    experiment_id=f"exp_rf_{idx}",
                    candidate_id="cand_01",
                    dataset_id=f"ds_{idx}",
                    dataset_version="v1",
                    metric_name="f1",
                    metric_value=0.85 + 0.02 * idx,
                    direction="maximize",
                    evaluation_stage=EvaluationStage.CROSS_VALIDATION,
                    split_identity="split_01",
                    evaluation_protocol="stratified_kfold",
                    estimator_id="clf_random_forest",
                )
            )
            repo.record_resource_usage(
                MeasuredResourceRecord(
                    resource_id=f"res_{idx}",
                    run_id=rid,
                    duration_seconds=1.5 * idx,
                )
            )

        # Logistic regression succeeded in run_k1, failed in run_k2
        repo.record_trial(
            ExperimentTrialRecord(
                trial_record_id="trl_lr_1",
                run_id="run_k1",
                experiment_id="exp_lr_1",
                candidate_id="cand_02",
                estimator_id="clf_logistic_regression",
                status="succeeded",
            )
        )
        repo.record_metric(
            ExperimentMetricRecord(
                metric_id="met_lr_1",
                run_id="run_k1",
                trial_id="trl_lr_1",
                experiment_id="exp_lr_1",
                candidate_id="cand_02",
                dataset_id="ds_1",
                dataset_version="v1",
                metric_name="f1",
                metric_value=0.79,
                direction="maximize",
                evaluation_stage=EvaluationStage.CROSS_VALIDATION,
                split_identity="split_01",
                evaluation_protocol="stratified_kfold",
                estimator_id="clf_logistic_regression",
            )
        )
        repo.record_failure(
            ExperimentFailureRecord(
                failure_id="fail_lr_2",
                run_id="run_k2",
                candidate_id="cand_02",
                failure_category=FailureCategory.PREPROCESSING,
                estimator_id="clf_logistic_regression",
                diagnostic_summary="Unscaled features failed to converge.",
            )
        )

        retriever = ExperienceRetriever(repo)
        res = retriever.retrieve(
            ExperienceQuery(
                task_type="binary_classification",
                dataset_descriptor=_desc("ds_target"),
                primary_metric="f1",
                validation_protocol="stratified_kfold",
            )
        )

        ev_types = {k.evidence_type for k in res.knowledge_items}
        assert {
            EvidenceType.OBSERVED_RESULT,
            EvidenceType.RECURRING_PATTERN,
            EvidenceType.POSSIBLE_EXPLANATION,
        }.issubset(ev_types)

        rf_patterns = [
            k
            for k in res.knowledge_items
            if k.estimator_id == "clf_random_forest"
            and k.evidence_type == EvidenceType.RECURRING_PATTERN
        ]
        assert len(rf_patterns) == 1
        assert rf_patterns[0].support_count == 2
        assert rf_patterns[0].evidence_strength == EvidenceStrength.STRONG
        assert set(rf_patterns[0].supporting_experiment_ids) == {"exp_rf_1", "exp_rf_2"}

        lr_contra = [
            k
            for k in res.knowledge_items
            if k.estimator_id == "clf_logistic_regression"
            and k.category == KnowledgeCategory.CONTRADICTORY_OUTCOME
        ]
        assert lr_contra
        assert any(k.evidence_strength == EvidenceStrength.CONFLICTING for k in lr_contra)
        assert any(k.contradictory_run_ids == ("run_k2",) for k in lr_contra)
    finally:
        repo.close()
