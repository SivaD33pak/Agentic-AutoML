"""Tests for D2.5 — Hybrid sampling, accuracy labels, and F3 contract validation (XIV-33)."""

from __future__ import annotations

import pandas as pd
import pytest

from agentic_automl.contracts import (
    DatasetReference,
    deserialize_contract_json,
    serialize_contract_json,
)
from agentic_automl.data import (
    AccuracyLabel,
    AccuracyResultMetadata,
    D2ProfilingSettings,
    DatasetProfile,
    DatasetProfiler,
    SamplingParameters,
    SamplingStrategy,
)


@pytest.mark.unit
def test_hybrid_sampling_labels_estimated_with_seed_and_roundtrips_f3_json() -> None:
    n = 120
    df = pd.DataFrame(
        {
            "f_num": [float(i) for i in range(n)],
            "f_cat": ["x" if i % 2 == 0 else "y" for i in range(n)],
            "y": [i % 2 for i in range(n)],
        }
    )
    settings = D2ProfilingSettings(
        sampling_row_threshold=50,
        sample_size=30,
        sampling_seed=42,
    )
    profiler = DatasetProfiler(settings)
    ref = DatasetReference(
        dataset_id="ds_hybrid",
        dataset_version="v1",
        fingerprint_sha256="b" * 64,
        row_count=n,
        column_count=3,
    )

    p1 = profiler.profile_dataframe(df, dataset_reference=ref, target_column="y")
    p2 = profiler.profile_dataframe(df, dataset_reference=ref, target_column="y")

    # Full-data checks stay Exact; sampled distribution checks are Estimated with full metadata.
    assert p1.schema_accuracy.label == AccuracyLabel.EXACT
    assert p1.target_accuracy.label == AccuracyLabel.EXACT
    assert p1.distributions_accuracy.label == AccuracyLabel.ESTIMATED
    assert p1.sampling_parameters is not None
    assert p1.sampling_parameters.strategy == SamplingStrategy.SIMPLE_RANDOM
    assert p1.sampling_parameters.sample_size == 30
    assert p1.sampling_parameters.population_size == n
    assert p1.sampling_parameters.random_seed == 42
    assert p1.numeric_summaries[0] == p2.numeric_summaries[0]

    raw_json = serialize_contract_json(p1)
    restored = deserialize_contract_json(
        DatasetProfile,
        raw_json,
        expected_schema_name="d2.dataset_profile",
    )
    assert restored.profile_id == p1.profile_id
    assert restored.distributions_accuracy.label == AccuracyLabel.ESTIMATED


@pytest.mark.unit
def test_accuracy_result_metadata_rejects_misleading_labels() -> None:
    with pytest.raises(ValueError, match="requires sampling parameters"):
        AccuracyResultMetadata(label=AccuracyLabel.ESTIMATED, method="sample")

    with pytest.raises(ValueError, match="must not include sampling"):
        AccuracyResultMetadata(
            label=AccuracyLabel.EXACT,
            method="full",
            sampling=SamplingParameters(
                strategy=SamplingStrategy.SIMPLE_RANDOM,
                sample_size=10,
                population_size=100,
                random_seed=42,
                fraction=0.1,
            ),
        )

    with pytest.raises(ValueError, match="requires an explicit reason"):
        AccuracyResultMetadata(label=AccuracyLabel.INCOMPLETE, method="timeout")
