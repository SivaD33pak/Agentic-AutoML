"""Tests for D2.2 — Missing-value and duplicate integrity analysis (XIV-30)."""

from __future__ import annotations

import pandas as pd
import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import DatasetReference
from agentic_automl.data import (
    AccuracyLabel,
    D2ProfilingSettings,
    DatasetManager,
    DatasetProfiler,
    ProfileWarningCode,
    ProfilingStatus,
)


@pytest.mark.unit
def test_missingness_encodings_comissing_and_duplicate_rows_preserved(
    isolated_workspace: ManagedWorkspace,
) -> None:
    csv_bytes = (
        b"f1,f2,f3,empty_c,y\n"
        b"1,NA,null,,0\n"
        b"1,NA,null,,0\n"
        b"2,10,20,,1\n"
        b"3,?,N/A,,1\n"
        b"4,30,40,,0\n"
    )
    manager = DatasetManager(isolated_workspace)
    intake = manager.ingest_bytes(csv_bytes, filename="miss_dup.csv", dataset_name="miss_dup")
    assert intake.version_record is not None

    ver = intake.version_record
    csv_path = manager.resolve_version_file(ver.dataset_id, ver.version_id)
    original_bytes = csv_path.read_bytes()

    profile = DatasetProfiler().profile_dataset(
        manager,
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        target_column="y",
    )

    miss = profile.missingness
    assert miss.accuracy.label == AccuracyLabel.EXACT
    assert miss.fully_empty_columns == ("empty_c",)
    assert "f2" in miss.high_missingness_columns
    assert "f3" in miss.high_missingness_columns
    assert ("f2", "f3") in miss.co_missing_column_groups
    assert miss.rows_with_any_missing == 5  # empty_c is missing on every row

    assert profile.duplicates.exact_duplicate_row_count == 1
    assert profile.duplicates.duplicate_rows_accuracy.label == AccuracyLabel.EXACT
    warn_codes = {w.code for w in profile.warnings}
    assert ProfileWarningCode.DUPLICATE_ROWS in warn_codes
    assert ProfileWarningCode.EMPTY_COLUMN in warn_codes
    assert csv_path.read_bytes() == original_bytes


@pytest.mark.unit
def test_duplicate_column_names_and_bounded_duplicate_row_skip() -> None:
    # Direct DataFrame call covers duplicate column names & resource-limited duplicate scan.
    df = pd.DataFrame(
        [
            ["1", "10", "0"],
            ["2", "20", "1"],
            ["3", "30", "0"],
            ["4", "40", "1"],
            ["5", "50", "0"],
        ],
        columns=["dup_col", "dup_col", "target"],
    )
    settings = D2ProfilingSettings(max_exact_duplicate_rows=3)
    profile = DatasetProfiler(settings).profile_dataframe(
        df,
        dataset_reference=DatasetReference(dataset_id="ds_dup", dataset_version="v1"),
        target_column="target",
    )

    assert profile.status == ProfilingStatus.PARTIAL
    assert profile.duplicates.duplicate_column_names == ("dup_col",)
    assert profile.duplicates.duplicate_rows_accuracy.label == AccuracyLabel.INCOMPLETE
    assert profile.duplicates.duplicate_rows_accuracy.reason is not None
    assert profile.duplicates.exact_duplicate_row_count is None
