"""Tests for D2.1 — Dataset schema and structural profiling (XIV-29)."""

from __future__ import annotations

import pandas as pd
import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import DatasetReference
from agentic_automl.data import (
    AccuracyLabel,
    D2ProfilingSettings,
    DataError,
    DatasetManager,
    DatasetProfiler,
    LogicalColumnType,
    ProfilingErrorCode,
)


@pytest.mark.unit
def test_schema_profiling_mixed_types_empty_constant_and_non_mutation(
    isolated_workspace: ManagedWorkspace,
) -> None:
    csv_bytes = (
        b"record_id,flag,const_col,empty_col,event_date,notes,price,target\n"
        b"ID_1,true,fixed,,2026-01-01,short text note here,10.5,1\n"
        b"ID_2,false,fixed,,2026-01-02,another text note here,20.5,0\n"
        b"ID_3,true,fixed,,2026-01-03,third longer text note,bad_num,1\n"
        b"ID_4,false,fixed,,2026-01-04,fourth longer text note,30.0,0\n"
        b"ID_5,true,fixed,,2026-01-05,fifth longer text note,40.0,1\n"
    )
    manager = DatasetManager(isolated_workspace)
    intake = manager.ingest_bytes(csv_bytes, filename="mixed.csv", dataset_name="mixed_ds")
    assert intake.accepted and intake.version_record is not None

    ver = intake.version_record
    csv_path = manager.resolve_version_file(ver.dataset_id, ver.version_id)
    before_bytes = csv_path.read_bytes()

    profiler = DatasetProfiler()
    profile = profiler.profile_dataset(
        manager,
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        target_column="target",
    )

    assert profile.dataset_reference.dataset_id == ver.dataset_id
    assert profile.dataset_reference.dataset_version == ver.version_id
    assert profile.dataset_reference.fingerprint_sha256 == ver.content_hash
    assert profile.row_count == 5
    assert profile.column_count == 8
    assert profile.schema_accuracy.label == AccuracyLabel.EXACT

    by_name = {c.column_name: c for c in profile.columns}
    assert by_name["record_id"].is_potential_identifier is True
    assert by_name["flag"].logical_type == LogicalColumnType.BOOLEAN
    assert by_name["const_col"].is_constant is True
    assert by_name["empty_col"].logical_type == LogicalColumnType.EMPTY
    assert by_name["empty_col"].is_empty is True
    assert by_name["event_date"].logical_type == LogicalColumnType.DATE_LIKE
    assert by_name["price"].logical_type == LogicalColumnType.FLOAT
    assert by_name["price"].inconsistent_type_count == 1
    assert "0/1" in by_name["target"].type_evidence

    # Source dataset file must never be mutated by profiling.
    assert csv_path.read_bytes() == before_bytes


@pytest.mark.unit
def test_schema_profiling_rejects_unknown_target_and_column_limit(
    isolated_workspace: ManagedWorkspace,
) -> None:
    df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [2, 4, 6, 8, 10], "y": [0, 1, 0, 1, 0]})
    profiler = DatasetProfiler(D2ProfilingSettings(max_columns_to_profile=2))

    manager = DatasetManager(isolated_workspace)
    intake = manager.ingest_bytes(b"a,b,y\n1,2,0\n3,4,1\n5,6,0\n", filename="cols.csv")
    assert intake.version_record is not None

    with pytest.raises(DataError) as exc_limit:
        profiler.profile_dataset(
            manager,
            dataset_id=intake.version_record.dataset_id,
            version_id=intake.version_record.version_id,
            target_column="y",
        )
    assert exc_limit.value.error_info.code == ProfilingErrorCode.LIMIT_EXCEEDED.value

    with pytest.raises(DataError) as exc_target:
        DatasetProfiler().profile_dataframe(
            df,
            dataset_reference=DatasetReference(dataset_id="ds_x", dataset_version="v1"),
            target_column="missing_target",
        )
    assert exc_target.value.error_info.code == ProfilingErrorCode.INVALID_TARGET.value
