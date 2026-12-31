"""Tests for E2.1 — Structured Task & Dataset Compatibility Retrieval (XIV-121)."""

from __future__ import annotations

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.memory import (
    EvaluationStage,
    ExperienceQuery,
    ExperienceRetriever,
    ExperimentMetricRecord,
    ExperimentPlanRecord,
    ExperimentRepository,
    ExperimentRunRecord,
    ExperimentTrialRecord,
    MemoryAccessContext,
    RetrievalStatus,
    SafeDatasetDescriptor,
)


def _desc(
    ds_id: str,
    *,
    rows: int = 200,
    cols: int = 8,
    num: int = 5,
    cat: int = 2,
    miss: float = 1.0,
    imb: bool = False,
) -> SafeDatasetDescriptor:
    return SafeDatasetDescriptor(
        dataset_id=ds_id,
        dataset_version="v1",
        fingerprint_sha256="2" * 64,
        row_count=rows,
        column_count=cols,
        numerical_count=num,
        categorical_count=cat,
        overall_missing_pct=miss,
        is_imbalanced=imb,
    )


@pytest.mark.unit
def test_structured_retrieval_task_mismatch_and_visible_differences(
    isolated_workspace: ManagedWorkspace,
) -> None:
    repo = ExperimentRepository(isolated_workspace)
    try:
        retriever = ExperienceRetriever(repo)

        # Empty DB -> explicit NO_HISTORY
        empty_res = retriever.retrieve(
            ExperienceQuery(
                task_type="binary_classification",
                dataset_descriptor=_desc("ds_q"),
            )
        )
        assert empty_res.status == RetrievalStatus.NO_HISTORY
        assert empty_res.cases == ()

        # Seed 1 compatible binary classification run + 1 incompatible regression run
        repo.create_run(
            ExperimentRunRecord(
                run_id="run_clf_01",
                correlation_id="corr_1",
                request_id="req_1",
                task_type="binary_classification",
                objective_sanitized="Predict churn",
                primary_metric="f1",
                validation_protocol="stratified_kfold",
                lifecycle_status="COMPLETED",
                dataset_descriptor=_desc("ds_clf", rows=250, cols=8, num=5, cat=2),
            )
        )
        repo.record_plan(
            ExperimentPlanRecord(
                plan_id="plan_clf_01",
                run_id="run_clf_01",
                model_family="bagging_ensemble",
                estimator_id="clf_random_forest",
                preprocessing_steps=("num_imputer_median", "encoder_onehot"),
                primary_metric="f1",
                validation_protocol="stratified_kfold",
                rationale="Tree ensemble for mixed features",
            )
        )
        repo.record_trial(
            ExperimentTrialRecord(
                trial_record_id="trl_clf_01",
                run_id="run_clf_01",
                experiment_id="exp_clf_01",
                candidate_id="cand_01",
                plan_id="plan_clf_01",
                estimator_id="clf_random_forest",
                status="succeeded",
            )
        )
        repo.record_metric(
            ExperimentMetricRecord(
                metric_id="met_clf_01",
                run_id="run_clf_01",
                trial_id="trl_clf_01",
                experiment_id="exp_clf_01",
                candidate_id="cand_01",
                dataset_id="ds_clf",
                dataset_version="v1",
                metric_name="f1",
                metric_value=0.88,
                direction="maximize",
                evaluation_stage=EvaluationStage.CROSS_VALIDATION,
                split_identity="split_01",
                evaluation_protocol="stratified_kfold",
                estimator_id="clf_random_forest",
            )
        )

        # Incompatible regression run
        repo.create_run(
            ExperimentRunRecord(
                run_id="run_reg_01",
                correlation_id="corr_2",
                request_id="req_2",
                task_type="regression",
                objective_sanitized="Predict price",
                primary_metric="rmse",
                validation_protocol="kfold",
                lifecycle_status="COMPLETED",
                dataset_descriptor=_desc("ds_reg", rows=250, cols=8, num=5, cat=2),
            )
        )

        res = retriever.retrieve(
            ExperienceQuery(
                task_type="binary_classification",
                dataset_descriptor=_desc("ds_cur", rows=200, cols=8, num=5, cat=2),
                primary_metric="f1",
                validation_protocol="stratified_kfold",
                access_context=MemoryAccessContext(),
            )
        )
        assert res.status == RetrievalStatus.MATCHED
        assert [c.run_id for c in res.cases] == ["run_clf_01"]
        assert res.cases[0].matches

        # Querying for regression excludes classification run and matches only regression run
        reg_res = retriever.retrieve(
            ExperienceQuery(
                task_type="regression",
                dataset_descriptor=_desc("ds_cur_reg", rows=200, cols=8, num=5, cat=2),
                primary_metric="rmse",
            )
        )
        assert [c.run_id for c in reg_res.cases] == ["run_reg_01"]
    finally:
        repo.close()
