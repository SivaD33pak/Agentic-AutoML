"""Tests for D3.3 — Deterministic difficulty indicators and complexity levels (XIV-36)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import BudgetReference, DatasetReference
from agentic_automl.data import (
    ComplexityLevel,
    D3TaskSettings,
    DatasetManager,
    DatasetProfiler,
    DecisionSource,
    NormalizedUserRequest,
    ParsingMetadata,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)


@pytest.mark.unit
def test_complexity_classification_low_medium_high_and_deterministic_repeatability(
    isolated_workspace: ManagedWorkspace,
    synthetic_classification_csv: Path,
) -> None:
    manager = DatasetManager(isolated_workspace)
    ver = manager.ingest_local_path(synthetic_classification_csv).version_record
    assert ver is not None

    req = build_normalized_request(
        request_id="req_comp",
        version_record=ver,
        objective_original="Predict churn classification",
        target_column="churn",
        target_confirmed_by_user=True,
    )
    prof = DatasetProfiler().profile_dataset(
        manager,
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        target_column="churn",
        task_hint=SupportedTaskHint.CLASSIFICATION,
    )

    # Low complexity when row thresholds consider 20 rows normal and features are simple.
    low_analyzer = TaskAnalyzer(D3TaskSettings(small_dataset_rows=10))
    r1 = low_analyzer.assess(req, prof)
    r2 = low_analyzer.assess(req, prof)
    assert r1.complexity.level == ComplexityLevel.LOW
    assert r1.complexity == r2.complexity

    # Medium complexity with small-sample regime + tight budget + heterogeneity.
    med_analyzer = TaskAnalyzer(D3TaskSettings(small_dataset_rows=100))
    r_med = med_analyzer.assess(
        req,
        prof,
        resource_budget=BudgetReference(budget_id="b1", timeout_seconds=30.0, max_candidates=2),
    )
    assert r_med.complexity.level == ComplexityLevel.MEDIUM
    assert any(ind.source == "F1" for ind in r_med.complexity.indicators)

    # High complexity with high dimensionality + heterogeneity + multiclass imbalance.
    n = 60
    cols: dict[str, list[object]] = {
        f"num_{i}": [float((j + i) % 7) for j in range(n)] for i in range(15)
    }
    cols["cat_group"] = [f"grp_{j % 4}" for j in range(n)]
    cols["bool_flag"] = ["true" if j % 2 == 0 else "false" for j in range(n)]
    cols["y"] = [0] * 40 + [1] * 10 + [2] * 4 + [3] * 3 + [4] * 3
    df_high = pd.DataFrame(cols)
    ref_high = DatasetReference(
        dataset_id="ds_high", dataset_version="v1", row_count=n, column_count=len(cols)
    )
    prof_high = DatasetProfiler().profile_dataframe(
        df_high,
        dataset_reference=ref_high,
        target_column="y",
        task_hint=SupportedTaskHint.CLASSIFICATION,
    )
    req_high = NormalizedUserRequest(
        request_id="req_high",
        dataset_reference=ref_high,
        objective_original="Predict multiclass target",
        task_hint=SupportedTaskHint.CLASSIFICATION,
        target_column="y",
        target_confirmation_source=DecisionSource.USER_CONFIRMED,
        parsing=ParsingMetadata(
            encoding="utf-8",
            delimiter=",",
            has_header=True,
            column_names=tuple(df_high.columns),
            row_count=n,
            column_count=len(cols),
            decision_source=DecisionSource.SYSTEM_DETECTED,
        ),
    )
    r_high = TaskAnalyzer(
        D3TaskSettings(large_dataset_rows=1000, medium_feature_count=5, high_feature_count=10)
    ).assess(req_high, prof_high)
    assert r_high.complexity.level == ComplexityLevel.HIGH
    assert any("imbalance" in rule for rule in r_high.complexity.contributing_rules)
