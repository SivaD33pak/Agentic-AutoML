"""Tests for D3.4 — Distinct planning uncertainty assessment (XIV-37)."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import (
    AccuracyLabel,
    AccuracyResultMetadata,
    D2ProfilingSettings,
    D3TaskSettings,
    DatasetManager,
    DatasetProfiler,
    ProfilingStatus,
    SamplingParameters,
    SamplingStrategy,
    TaskAnalyzer,
    UncertaintyLevel,
    build_normalized_request,
)


@pytest.mark.unit
def test_uncertainty_distinct_from_complexity_and_reflects_d2_accuracy_labels(
    isolated_workspace: ManagedWorkspace,
    synthetic_classification_csv: Path,
) -> None:
    manager = DatasetManager(isolated_workspace)
    ver = manager.ingest_local_path(synthetic_classification_csv).version_record
    assert ver is not None

    req = build_normalized_request(
        request_id="req_unc",
        version_record=ver,
        objective_original="Predict churn classification",
        target_column="churn",
        target_confirmed_by_user=True,
    )
    prof_exact = DatasetProfiler().profile_dataset(
        manager,
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        target_column="churn",
    )
    res_low = TaskAnalyzer(D3TaskSettings(small_dataset_rows=10)).assess(req, prof_exact)
    assert res_low.uncertainty.level == UncertaintyLevel.LOW
    assert res_low.uncertainty.affected_accuracy_labels == ()

    # Estimated distributions + leakage warning -> MEDIUM uncertainty while remaining distinct.
    prof_est = DatasetProfiler(
        D2ProfilingSettings(sampling_row_threshold=10, sample_size=12, sampling_seed=42)
    ).profile_dataset(
        manager,
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        target_column="churn",
    )
    prof_partial = prof_est.model_copy(
        update={
            "status": ProfilingStatus.PARTIAL,
            "distributions_accuracy": AccuracyResultMetadata(
                label=AccuracyLabel.ESTIMATED,
                method="sample",
                sampling=SamplingParameters(
                    strategy=SamplingStrategy.SIMPLE_RANDOM,
                    sample_size=12,
                    population_size=20,
                    random_seed=42,
                    fraction=0.6,
                ),
            ),
        }
    )
    res_med = TaskAnalyzer().assess(req, prof_partial)
    assert res_med.uncertainty.level in {UncertaintyLevel.MEDIUM, UncertaintyLevel.HIGH}
    assert AccuracyLabel.ESTIMATED in res_med.uncertainty.affected_accuracy_labels

    # Conflicting / ambiguous task -> HIGH uncertainty.
    amb_req = req.model_copy(
        update={"objective_original": "Predict price and churn", "confirmations": ()}
    )
    res_high = TaskAnalyzer().assess(amb_req, prof_partial)
    assert res_high.uncertainty.level == UncertaintyLevel.HIGH
