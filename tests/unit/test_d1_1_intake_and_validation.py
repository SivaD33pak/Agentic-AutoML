"""Tests for D1.1 — Safe dataset intake, structural validation, and F1 limits (XIV-24)."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentic_automl.config import ManagedWorkspace, SettingsRegistry, WorkspaceArea
from agentic_automl.data import (
    DataError,
    DataErrorCode,
    DataIntakeSettings,
    DatasetManager,
    ParsingConfirmation,
    sanitize_filename,
)


@pytest.mark.unit
def test_settings_compose_with_f1_and_enforce_intake_limits(
    isolated_workspace: ManagedWorkspace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AGENTIC_AUTOML_DATA_MAX_ROWS", "3")
    monkeypatch.setenv("AGENTIC_AUTOML_DATA_MAX_COLUMNS", "2")
    monkeypatch.setenv("AGENTIC_AUTOML_DATA_MAX_FILE_SIZE_BYTES", "128")

    registry = SettingsRegistry()
    registry.register("data", DataIntakeSettings)
    composed = registry.load()
    settings = composed.get_domain("data", DataIntakeSettings)
    assert settings.max_rows == 3
    assert settings.max_columns == 2
    assert settings.max_file_size_bytes == 128

    manager = DatasetManager(isolated_workspace, settings=settings)

    # Boundary pass: 3 data rows, 2 columns, <= 128 bytes.
    ok_csv = b"x,y\n1,0\n2,1\n3,0\n"
    res = manager.ingest_bytes(ok_csv, filename="boundary.csv")
    assert res.accepted is True
    assert res.version_record is not None
    assert res.version_record.parsing.row_count == 3
    assert res.version_record.parsing.column_count == 2

    # Over max_rows -> LIMIT_EXCEEDED.
    with pytest.raises(DataError) as exc_rows:
        manager.ingest_bytes(b"x,y\n1,0\n2,1\n3,0\n4,1\n", filename="too_many_rows.csv")
    assert exc_rows.value.error_info.code == DataErrorCode.LIMIT_EXCEEDED.value

    # Over max_columns -> LIMIT_EXCEEDED.
    with pytest.raises(DataError) as exc_cols:
        manager.ingest_bytes(b"a,b,c\n1,2,3\n", filename="too_many_cols.csv")
    assert exc_cols.value.error_info.code == DataErrorCode.LIMIT_EXCEEDED.value

    # Over max_file_size_bytes -> LIMIT_EXCEEDED.
    with pytest.raises(DataError) as exc_size:
        manager.ingest_bytes(b"x,y\n" + (b"1,2\n" * 40), filename="too_big.csv")
    assert exc_size.value.error_info.code == DataErrorCode.LIMIT_EXCEEDED.value


@pytest.mark.unit
def test_ingest_local_path_and_managed_selection(
    isolated_workspace: ManagedWorkspace,
    synthetic_classification_csv: Path,
) -> None:
    manager = DatasetManager(isolated_workspace)
    res = manager.ingest_local_path(synthetic_classification_csv)
    assert res.accepted is True
    assert res.dataset_record is not None
    assert res.version_record is not None
    assert res.dataset_reference is not None
    assert res.dataset_reference.row_count == 20
    assert res.dataset_reference.column_count == 5

    selected = manager.select_managed_dataset(res.dataset_record.dataset_id)
    assert selected.accepted is True
    assert selected.reused_existing is True
    assert selected.dataset_reference == res.dataset_reference


@pytest.mark.unit
def test_rejects_empty_malformed_unsupported_inaccessible_and_unsafe_paths(
    isolated_workspace: ManagedWorkspace,
    tmp_path: Path,
) -> None:
    manager = DatasetManager(isolated_workspace)

    # Unsupported extension & path traversal filenames.
    for bad_name, expected_code in (
        ("../escape.csv", DataErrorCode.PATH_UNSAFE),
        ("sub/data.csv", DataErrorCode.PATH_UNSAFE),
        ("data.parquet", DataErrorCode.UNSUPPORTED_FORMAT),
        ("data.xlsx", DataErrorCode.UNSUPPORTED_FORMAT),
    ):
        with pytest.raises(DataError) as exc_name:
            sanitize_filename(bad_name)
        assert exc_name.value.error_info.code == expected_code.value

    # External path rejected when allow_external_local_paths=False.
    ext_csv = tmp_path / "external.csv"
    ext_csv.write_text("a,b\n1,2\n", encoding="utf-8")
    strict_mgr = DatasetManager(
        isolated_workspace,
        settings=DataIntakeSettings(allow_external_local_paths=False),
    )
    with pytest.raises(DataError) as exc_ext:
        strict_mgr.ingest_local_path(ext_csv)
    assert exc_ext.value.error_info.code == DataErrorCode.PATH_UNSAFE.value

    # Missing file -> FILE_UNAVAILABLE.
    with pytest.raises(DataError) as exc_missing:
        manager.ingest_local_path(tmp_path / "does_not_exist.csv")
    assert exc_missing.value.error_info.code == DataErrorCode.FILE_UNAVAILABLE.value

    # Empty CSV -> EMPTY_DATASET.
    with pytest.raises(DataError) as exc_empty:
        manager.ingest_bytes(b"   \n", filename="empty.csv")
    assert exc_empty.value.error_info.code == DataErrorCode.EMPTY_DATASET.value

    # Header only (0 data rows) -> EMPTY_DATASET when header is confirmed.
    with pytest.raises(DataError) as exc_header_only:
        manager.ingest_bytes(
            b"col_a,col_b\n",
            filename="header_only.csv",
            parsing_confirmation=ParsingConfirmation(has_header=True),
        )
    assert exc_header_only.value.error_info.code == DataErrorCode.EMPTY_DATASET.value

    # Ragged rows -> MALFORMED_CSV (without leaking raw row data in error message).
    with pytest.raises(DataError) as exc_ragged:
        manager.ingest_bytes(
            b"a,b\n1,secret_val\n2\n",
            filename="ragged.csv",
            parsing_confirmation=ParsingConfirmation(delimiter=",", has_header=True),
        )
    assert exc_ragged.value.error_info.code == DataErrorCode.MALFORMED_CSV.value
    assert "secret_val" not in exc_ragged.value.error_info.message

    # Unclosed quote -> MALFORMED_CSV.
    with pytest.raises(DataError) as exc_quote:
        manager.ingest_bytes(b'a,b\n1,"unclosed\n', filename="unclosed.csv")
    assert exc_quote.value.error_info.code == DataErrorCode.MALFORMED_CSV.value

    # NUL byte binary payload -> MALFORMED_CSV.
    with pytest.raises(DataError) as exc_nul:
        manager.ingest_bytes(b"a,b\n1,\x002\n", filename="binary.csv")
    assert exc_nul.value.error_info.code == DataErrorCode.MALFORMED_CSV.value

    # Missing file size check before read on local_path.
    tiny_mgr = DatasetManager(
        isolated_workspace,
        settings=DataIntakeSettings(max_file_size_bytes=5),
    )
    with pytest.raises(DataError) as exc_stat_limit:
        tiny_mgr.ingest_local_path(ext_csv)
    assert exc_stat_limit.value.error_info.code == DataErrorCode.LIMIT_EXCEEDED.value
    assert (
        not isolated_workspace.area_path(WorkspaceArea.DATASETS)
        .joinpath("registry.json")
        .exists()
    )


@pytest.mark.unit
def test_missing_cell_values_are_accepted_for_d2_profiling(
    isolated_workspace: ManagedWorkspace,
) -> None:
    manager = DatasetManager(isolated_workspace)
    csv_with_missing = b"age,income,label\n25,,1\n,52000,0\n31,NA,1\n"
    res = manager.ingest_bytes(csv_with_missing, filename="missing_values.csv")
    assert res.accepted is True
    assert res.version_record is not None
    assert res.version_record.parsing.row_count == 3
