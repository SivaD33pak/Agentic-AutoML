"""Tests for D2.3 — Numerical and categorical distributions and IQR outliers (XIV-31)."""

from __future__ import annotations

import pandas as pd
import pytest

from agentic_automl.contracts import DatasetReference
from agentic_automl.data import (
    AccuracyLabel,
    D2ProfilingSettings,
    DatasetProfiler,
    ProfileWarningCode,
    ProfilingStatus,
)


@pytest.mark.unit
def test_numeric_iqr_outliers_categorical_suppression_and_determinism() -> None:
    df = pd.DataFrame(
        {
            "amount": [10.0, 11.0, 12.0, 10.5, 11.5, 10.2, 11.8, 12.1, 10.9, 500.0],
            "segment": ["a", "a", "b", "b", "a", "c", "a", "b", "a", "b"],
            "high_card_code": [f"CODE_{i:04d}" for i in range(10)],
            "y": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        }
    )
    settings = D2ProfilingSettings(high_cardinality_threshold=8)
    profiler = DatasetProfiler(settings)
    ref = DatasetReference(dataset_id="ds_dist", dataset_version="v1")

    p1 = profiler.profile_dataframe(df, dataset_reference=ref, target_column="y")
    p2 = profiler.profile_dataframe(df, dataset_reference=ref, target_column="y")

    num_map = {n.column_name: n for n in p1.numeric_summaries}
    amt = num_map["amount"]
    assert amt.count == 10
    assert amt.outlier_indicator is not None
    assert amt.outlier_indicator.method == "iqr"
    assert amt.outlier_indicator.outlier_count == 1
    assert any(w.code == ProfileWarningCode.OUTLIERS_DETECTED for w in p1.warnings)

    cat_map = {c.column_name: c for c in p1.categorical_summaries}
    assert cat_map["segment"].top_categories_suppressed is False
    assert [tc.value for tc in cat_map["segment"].top_categories] == ["a", "b", "c"]

    # High-cardinality/identifier column must suppress raw top category values.
    assert cat_map["high_card_code"].is_high_cardinality is True
    assert cat_map["high_card_code"].top_categories_suppressed is True
    assert cat_map["high_card_code"].top_categories == ()

    # Deterministic stats across identical runs.
    assert p1.numeric_summaries == p2.numeric_summaries
    assert p1.categorical_summaries == p2.categorical_summaries


@pytest.mark.unit
def test_time_bounded_profiling_marks_incomplete_honestly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5], "y": [0, 1, 0, 1, 0]})
    times = iter([0.0, 999.0, 999.0])
    monkeypatch.setattr("agentic_automl.data.profiling.time.monotonic", lambda: next(times, 999.0))

    profile = DatasetProfiler(D2ProfilingSettings(max_profiling_seconds=1.0)).profile_dataframe(
        df,
        dataset_reference=DatasetReference(dataset_id="ds_t", dataset_version="v1"),
        target_column="y",
    )
    assert profile.status == ProfilingStatus.PARTIAL
    assert profile.distributions_accuracy.label == AccuracyLabel.INCOMPLETE
    assert profile.distributions_accuracy.reason is not None
