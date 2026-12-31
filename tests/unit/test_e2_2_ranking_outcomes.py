"""Tests for E2.2 — Bounded Deterministic Ranking & Outcome Types (XIV-122)."""

from __future__ import annotations

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.memory import (
    EvaluationStage,
    ExperienceQuery,
    ExperienceRetriever,
    ExperimentFailureRecord,
    ExperimentMetricRecord,
    ExperimentRepository,
    ExperimentRunRecord,
    ExperimentTrialRecord,
    FailureCategory,
    MemorySettings,
    RetrievalStatus,
    SafeDatasetDescriptor,
)


def _desc(ds_id: str, rows: int = 300) -> SafeDatasetDescriptor:
    return SafeDatasetDescriptor(
        dataset_id=ds_id,
        dataset_version="v1",
        fingerprint_sha256="3" * 64,
        row_count=rows,
        column_count=10,
        numerical_count=7,
        categorical_count=2,
    )


@pytest.mark.unit
def test_deterministic_bounded_ranking_keeps_failed_and_partial_cases(
    isolated_workspace: ManagedWorkspace,
) -> None:
    repo = ExperimentRepository(isolated_workspace)
    try:
        # 1. Close successful run
        repo.create_run(
            ExperimentRunRecord(
                run_id="run_ok_close",
                correlation_id="corr_1",
                request_id="req_1",
                task_type="binary_classification",
                objective_sanitized="Goal 1",
                primary_metric="roc_auc",
                lifecycle_status="COMPLETED",
                dataset_descriptor=_desc("ds_1", rows=300),
            )
        )
        repo.record_trial(
            ExperimentTrialRecord(
                trial_record_id="trl_ok",
                run_id="run_ok_close",
                experiment_id="exp_ok",
                candidate_id="cand_01",
                estimator_id="clf_random_forest",
                status="succeeded",
            )
        )
        repo.record_metric(
            ExperimentMetricRecord(
                metric_id="met_ok",
                run_id="run_ok_close",
                trial_id="trl_ok",
                experiment_id="exp_ok",
                candidate_id="cand_01",
                dataset_id="ds_1",
                dataset_version="v1",
                metric_name="roc_auc",
                metric_value=0.90,
                direction="maximize",
                evaluation_stage=EvaluationStage.VALIDATION,
                split_identity="split_01",
                evaluation_protocol="holdout",
                estimator_id="clf_random_forest",
            )
        )

        # 2. Failed run (must NOT be discarded automatically!)
        repo.create_run(
            ExperimentRunRecord(
                run_id="run_failed_close",
                correlation_id="corr_2",
                request_id="req_2",
                task_type="binary_classification",
                objective_sanitized="Goal 2",
                primary_metric="roc_auc",
                lifecycle_status="FAILED",
                dataset_descriptor=_desc("ds_2", rows=300),
            )
        )
        repo.record_failure(
            ExperimentFailureRecord(
                failure_id="fail_close",
                run_id="run_failed_close",
                candidate_id="cand_01",
                failure_category=FailureCategory.PREPROCESSING,
                estimator_id="clf_svc",
                diagnostic_summary="Missing scaler caused convergence failure.",
            )
        )

        # 3. Incomplete / distant scale run (weak match)
        repo.create_run(
            ExperimentRunRecord(
                run_id="run_distant",
                correlation_id="corr_3",
                request_id="req_3",
                task_type="binary_classification",
                objective_sanitized="Goal 3",
                lifecycle_status="CANCELLED",
                dataset_descriptor=_desc("ds_3", rows=250_000),
            )
        )

        retriever = ExperienceRetriever(
            repo, settings=MemorySettings(e2_max_retrieved_cases=2)
        )
        q = ExperienceQuery(
            task_type="binary_classification",
            dataset_descriptor=_desc("ds_query", rows=300),
            primary_metric="roc_auc",
        )
        r1 = retriever.retrieve(q)
        r2 = retriever.retrieve(q)
        assert r1.status == RetrievalStatus.MATCHED
        assert len(r1.cases) == 2
        # Deterministic ordering across identical queries
        assert [c.run_id for c in r1.cases] == [c.run_id for c in r2.cases]
        outcomes = {c.run_id: c.outcome_kind for c in r1.cases}
        assert outcomes["run_ok_close"] == "success"
        assert outcomes["run_failed_close"] == "failure"
    finally:
        repo.close()
