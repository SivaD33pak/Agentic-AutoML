"""Tests for D2.4 — Target profiling and non-proof leakage indicators (XIV-32)."""

from __future__ import annotations

import pandas as pd
import pytest

from agentic_automl.contracts import DatasetReference
from agentic_automl.data import (
    DatasetProfiler,
    ProfileWarningCode,
    SupportedTaskHint,
)


@pytest.mark.unit
def test_imbalanced_classification_target_and_leakage_warnings_with_caveats() -> None:
    rows = 20
    target = [0] * 17 + [1] * 3
    df = pd.DataFrame(
        {
            "customer_id": [f"CUST_{i:03d}" for i in range(rows)],
            "post_outcome_flag": list(target),
            "feature_a": [float(i) for i in range(rows)],
            "churn": target,
        }
    )

    profile = DatasetProfiler().profile_dataframe(
        df,
        dataset_reference=DatasetReference(dataset_id="ds_imb", dataset_version="v1"),
        target_column="churn",
        task_hint=SupportedTaskHint.CLASSIFICATION,
    )

    tp = profile.target_profile
    assert tp is not None
    assert tp.target_column == "churn"
    assert tp.is_imbalanced is True
    assert tp.imbalance_ratio == pytest.approx(17 / 3, rel=1e-3)
    assert "1" in tp.rare_classes

    warn_codes = {w.code for w in profile.warnings}
    assert ProfileWarningCode.CLASS_IMBALANCE in warn_codes
    assert ProfileWarningCode.RARE_CLASSES in warn_codes
    assert ProfileWarningCode.POTENTIAL_LEAKAGE in warn_codes

    kinds_by_col = {
        (ind.column_name, ind.indicator_kind): ind for ind in profile.leakage_indicators
    }
    assert ("post_outcome_flag", "suspicious_column_name") in kinds_by_col
    assert ("post_outcome_flag", "near_exact_target_match") in kinds_by_col
    assert ("customer_id", "identifier_like_feature") in kinds_by_col
    assert all("not proof" in ind.caveat.lower() for ind in profile.leakage_indicators)


@pytest.mark.unit
def test_continuous_regression_target_high_correlation_and_redundant_features() -> None:
    x1 = [float(i) for i in range(15)]
    x2 = [2.0 * v + 1.0 for v in x1]
    y = [3.0 * v + 5.0 for v in x1]
    df = pd.DataFrame({"x1": x1, "x2": x2, "price": y})

    profile = DatasetProfiler().profile_dataframe(
        df,
        dataset_reference=DatasetReference(dataset_id="ds_reg", dataset_version="v1"),
        target_column="price",
        task_hint=SupportedTaskHint.REGRESSION,
    )

    assert profile.target_profile is not None
    assert profile.target_profile.numeric_validity_ratio == 1.0
    assert profile.target_profile.numeric_summary is not None
    assert len(profile.duplicates.redundant_feature_pairs) == 1
    assert any(
        ind.indicator_kind == "high_target_correlation" for ind in profile.leakage_indicators
    )
