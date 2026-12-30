"""Tests for D1.2 — CSV encoding, delimiter, header detection & confirmation (XIV-25)."""

from __future__ import annotations

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import (
    AmbiguityKind,
    DataError,
    DataErrorCode,
    DataIntakeSettings,
    DatasetManager,
    DecisionSource,
    ParsingConfirmation,
)


@pytest.mark.unit
def test_confident_csv_delimiters_and_bom_proceed_without_redundant_confirmation(
    isolated_workspace: ManagedWorkspace,
) -> None:
    manager = DatasetManager(isolated_workspace)

    # UTF-8 BOM + semicolon delimiter + clear header.
    bom_semi = "\ufefffeature_a;feature_b;target\n10;0.5;1\n20;1.5;0\n".encode()
    res_semi = manager.ingest_bytes(bom_semi, filename="semi.csv")
    assert res_semi.accepted is True
    assert res_semi.needs_confirmation is False
    assert res_semi.version_record is not None
    assert res_semi.version_record.parsing.encoding == "utf-8-sig"
    assert res_semi.version_record.parsing.delimiter == ";"
    assert res_semi.version_record.parsing.has_header is True
    assert res_semi.version_record.parsing.decision_source == DecisionSource.SYSTEM_DETECTED

    # Tab and pipe delimiters.
    tsv_res = manager.ingest_bytes(b"a\tb\ty\n1\t2\t0\n3\t4\t1\n", filename="tab.csv")
    assert tsv_res.accepted is True
    assert tsv_res.version_record is not None
    assert tsv_res.version_record.parsing.delimiter == "\t"

    pipe_res = manager.ingest_bytes(b"a|b|y\n1|2|0\n3|4|1\n", filename="pipe.csv")
    assert pipe_res.accepted is True
    assert pipe_res.version_record is not None
    assert pipe_res.version_record.parsing.delimiter == "|"


@pytest.mark.unit
def test_headerless_csv_generates_temp_names_without_consuming_first_row(
    isolated_workspace: ManagedWorkspace,
) -> None:
    manager = DatasetManager(isolated_workspace)
    headerless = b"1.5,2.5,0\n3.5,4.5,1\n5.5,6.5,0\n"

    pending = manager.ingest_bytes(headerless, filename="no_header.csv")
    assert pending.accepted is False
    assert pending.needs_confirmation is True
    assert AmbiguityKind.HEADER in pending.ambiguities
    assert pending.detection is not None
    assert pending.detection.has_header is False
    assert pending.detection.column_names == ("col_0", "col_1", "col_2")
    assert len(pending.detection.preview_rows) == 3

    confirmed = manager.ingest_bytes(
        headerless,
        filename="no_header.csv",
        parsing_confirmation=ParsingConfirmation(
            has_header=False,
            column_names=("f1", "f2", "label"),
        ),
    )
    assert confirmed.accepted is True
    assert confirmed.version_record is not None
    assert confirmed.version_record.parsing.has_header is False
    assert confirmed.version_record.parsing.row_count == 3
    assert confirmed.version_record.parsing.column_names == ("f1", "f2", "label")
    assert confirmed.version_record.parsing.decision_source == DecisionSource.USER_CONFIRMED


@pytest.mark.unit
def test_fallback_encoding_and_ambiguous_delimiter_require_confirmation(
    isolated_workspace: ManagedWorkspace,
) -> None:
    manager = DatasetManager(isolated_workspace)

    # cp1252 smart-quote / Euro byte invalid in UTF-8 triggers ENCODING ambiguity.
    cp1252_bytes = "city,price\nMünchen,100\nZürich,200\n".encode("cp1252")
    pending_enc = manager.ingest_bytes(cp1252_bytes, filename="cp1252.csv")
    assert pending_enc.accepted is False
    assert pending_enc.needs_confirmation is True
    assert AmbiguityKind.ENCODING in pending_enc.ambiguities

    confirmed_enc = manager.ingest_bytes(
        cp1252_bytes,
        filename="cp1252.csv",
        parsing_confirmation=ParsingConfirmation(encoding="cp1252"),
    )
    assert confirmed_enc.accepted is True
    assert confirmed_enc.version_record is not None
    assert confirmed_enc.version_record.parsing.encoding == "cp1252"

    # Both ',' and ';' split every row cleanly -> DELIMITER ambiguity.
    ambiguous_delim = b"a,b;c\n1,2;3\n4,5;6\n"
    pending_delim = manager.ingest_bytes(ambiguous_delim, filename="ambig_delim.csv")
    assert pending_delim.accepted is False
    assert pending_delim.needs_confirmation is True
    assert AmbiguityKind.DELIMITER in pending_delim.ambiguities

    confirmed_delim = manager.ingest_bytes(
        ambiguous_delim,
        filename="ambig_delim.csv",
        parsing_confirmation=ParsingConfirmation(delimiter=";", has_header=True),
    )
    assert confirmed_delim.accepted is True
    assert confirmed_delim.version_record is not None
    assert confirmed_delim.version_record.parsing.delimiter == ";"
    assert confirmed_delim.version_record.parsing.column_count == 2


@pytest.mark.unit
def test_unrecognized_encoding_fails_with_encoding_error(
    isolated_workspace: ManagedWorkspace,
) -> None:
    strict_enc = DatasetManager(
        isolated_workspace,
        settings=DataIntakeSettings(supported_encodings=("utf-8",)),
    )
    bad_bytes = b"col1,col2\n\xff\xfe,1\n"
    with pytest.raises(DataError) as exc_info:
        strict_enc.ingest_bytes(bad_bytes, filename="bad_enc.csv")
    assert exc_info.value.error_info.code == DataErrorCode.ENCODING_ERROR.value
