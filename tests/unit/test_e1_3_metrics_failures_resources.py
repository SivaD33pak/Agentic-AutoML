"""Tests for E1.3 — Contextual Metrics, Final-Test Separation, Failures & Resources (XIV-119)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agentic_automl.config import ManagedWorkspace
from agentic_automl.memory import (
    EvaluationStage,
    ExperimentFailureRecord,
    ExperimentMetricRecord,
    ExperimentRepository,
    ExperimentRunRecord,
    FailureCategory,
    MeasuredResourceRecord,
    SafeDatasetDescriptor,
)


def _descriptor() -> SafeDatasetDescriptor:
    return SafeDatasetDescriptor(
        dataset_id="ds_e13_001",
        dataset_version="v1",
        fingerprint_sha256="f" * 64,
        row_count=120,
        column_count=8,
        numerical_count=5,
        categorical_count=2,
    )


@pytest.mark.unit
def test_contextual_metrics_final_test_filtering_and_unqualified_rejection(
    isolated_workspace: ManagedWorkspace,
) -> None:
    repo = ExperimentRepository(isolated_workspace)
    try:
        repo.create_run(
            ExperimentRunRecord(
                run_id="run_e13_001",
                correlation_id="corr_e13_001",
                request_id="req_e13_001",
                task_type="binary_classification",
                objective_sanitized="Classify churn",
                lifecycle_status="COMPLETED",
                dataset_descriptor=_descriptor(),
            )
        )

        # Unqualified scalar metrics (NaN, empty split_identity) are strictly rejected
        with pytest.raises(ValidationError):
            ExperimentMetricRecord(
                metric_id="met_nan",
                run_id="run_e13_001",
                dataset_id="ds_e13_001",
                dataset_version="v1",
                metric_name="f1",
                metric_value=float("nan"),
                direction="maximize",
                evaluation_stage=EvaluationStage.VALIDATION,
                split_identity="split_01",
                evaluation_protocol="stratified_kfold",
            )
        with pytest.raises(ValidationError):
            ExperimentMetricRecord(
                metric_id="met_no_split",
                run_id="run_e13_001",
                dataset_id="ds_e13_001",
                dataset_version="v1",
                metric_name="f1",
                metric_value=0.81,
                direction="maximize",
                evaluation_stage=EvaluationStage.VALIDATION,
                split_identity="   ",
                evaluation_protocol="stratified_kfold",
            )

        # Record TRAINING, CROSS_VALIDATION, and FINAL_TEST metrics
        for mid, stage, val in (
            ("met_trn", EvaluationStage.TRAINING, 0.95),
            ("met_cv", EvaluationStage.CROSS_VALIDATION, 0.84),
            ("met_fin", EvaluationStage.FINAL_TEST, 0.82),
        ):
            repo.record_metric(
                ExperimentMetricRecord(
                    metric_id=mid,
                    run_id="run_e13_001",
                    experiment_id="exp_e13_001",
                    candidate_id="cand_01",
                    dataset_id="ds_e13_001",
                    dataset_version="v1",
                    metric_name="f1",
                    metric_value=val,
                    direction="maximize",
                    evaluation_stage=stage,
                    split_identity="split_hash_01",
                    evaluation_protocol="stratified_kfold",
                    estimator_id="clf_random_forest",
                )
            )

        # Default pre-selection query strictly excludes FINAL_TEST
        pre_only = repo.query_metrics(run_id="run_e13_001")
        assert [m.evaluation_stage for m in pre_only] == [
            EvaluationStage.TRAINING,
            EvaluationStage.CROSS_VALIDATION,
        ]
        all_metrics = repo.query_metrics(run_id="run_e13_001", exclude_final_test=False)
        assert len(all_metrics) == 3
        assert any(m.evaluation_stage == EvaluationStage.FINAL_TEST for m in all_metrics)
    finally:
        repo.close()


@pytest.mark.unit
def test_safe_failures_and_unfabricated_resource_measurements(
    isolated_workspace: ManagedWorkspace,
) -> None:
    # Unsafe PII or traceback in diagnostic_summary is rejected
    with pytest.raises(ValidationError):
        ExperimentFailureRecord(
            failure_id="fail_pii",
            run_id="run_e13_002",
            failure_category=FailureCategory.EXECUTION,
            diagnostic_summary="Failed on alice@example.com",
        )
    with pytest.raises(ValidationError):
        ExperimentFailureRecord(
            failure_id="fail_tb",
            run_id="run_e13_002",
            failure_category=FailureCategory.EXECUTION,
            diagnostic_summary="Traceback (most recent call last):\n  File x.py",
        )

    repo = ExperimentRepository(isolated_workspace)
    try:
        repo.create_run(
            ExperimentRunRecord(
                run_id="run_e13_002",
                correlation_id="corr_e13_002",
                request_id="req_e13_002",
                task_type="regression",
                objective_sanitized="Predict cost",
                lifecycle_status="FAILED",
                dataset_descriptor=_descriptor(),
            )
        )
        repo.record_failure(
            ExperimentFailureRecord(
                failure_id="fail_001",
                run_id="run_e13_002",
                candidate_id="cand_01",
                failure_category=FailureCategory.PREPROCESSING,
                error_code="M1.INVALID_CONFIG",
                estimator_id="reg_ridge",
                diagnostic_summary="Missing imputer for NaN numerical features.",
                recoverable=True,
            )
        )
        # Missing peak_memory_mb & cpu_seconds remain None (never fabricated!)
        res = repo.record_resource_usage(
            MeasuredResourceRecord(
                resource_id="res_001",
                run_id="run_e13_002",
                candidate_id="cand_01",
                duration_seconds=1.25,
            )
        )
        assert res.duration_unit == "seconds"
        assert res.peak_memory_mb is None
        assert res.cpu_seconds is None

        stored_res = repo.query_resources("run_e13_002")
        assert stored_res[0].peak_memory_mb is None
        assert stored_res[0].cpu_seconds is None
        failures = repo.query_failures(failure_category=FailureCategory.PREPROCESSING)
        assert failures[0].failure_id == "fail_001"
    finally:
        repo.close()
