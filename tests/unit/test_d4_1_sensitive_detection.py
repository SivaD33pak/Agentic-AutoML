"""Tests for D4.1 — Deterministic sensitive information detection (XIV-39)."""

from __future__ import annotations

import io
import logging
from pathlib import Path

import pytest

from agentic_automl.config import AppSettings, LogFormat, ManagedWorkspace, configure_logging
from agentic_automl.data import DatasetManager, DatasetProfiler
from agentic_automl.privacy import (
    DetectionMethod,
    PrivacySettings,
    SensitiveCategory,
    detect_sensitive_fields,
)


@pytest.mark.unit
def test_detects_synthetic_pii_unusual_column_names_and_logs_zero_raw_values(
    isolated_workspace: ManagedWorkspace,
    synthetic_pii_csv: Path,
    tmp_path: Path,
) -> None:
    log_stream = io.StringIO()
    configure_logging(
        AppSettings(
            environment="testing",
            workspace_root=tmp_path / "log_ws",
            log_format=LogFormat.JSON,
            log_level="INFO",
        ),
        stream=log_stream,
    )
    logging.getLogger("agentic_automl.privacy").setLevel(logging.INFO)

    manager = DatasetManager(isolated_workspace)
    ver = manager.ingest_local_path(synthetic_pii_csv).version_record
    assert ver is not None
    profile = DatasetProfiler().profile_dataset(
        manager,
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        target_column="approved",
    )

    report, raw_tokens = detect_sensitive_fields(
        manager,
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        profile=profile,
    )
    by_col = {f.column_name: f for f in report.findings}
    assert "email" in by_col
    assert "phone" in by_col
    assert "email" in raw_tokens
    assert "phone" in raw_tokens

    # Raw synthetic values must never appear in DetectionReport JSON or logs.
    report_json = report.model_dump_json()
    assert "synthetic.user00@example.test" not in report_json
    assert "555-0100" not in report_json
    assert "synthetic.user00@example.test" not in log_stream.getvalue()
    assert "555-0100" not in log_stream.getvalue()


@pytest.mark.unit
def test_unusual_column_name_value_detection_and_clean_dataset(
    isolated_workspace: ManagedWorkspace,
    synthetic_classification_csv: Path,
) -> None:
    manager = DatasetManager(isolated_workspace)
    unusual_csv = (
        b"col_alpha,col_beta,custom_secret_col,y\n"
        b"alice.test@example.test,123-45-6789,TOK-100,0\n"
        b"bob.test@example.test,987-65-4321,TOK-101,1\n"
        b"carol.test@example.test,555-44-3333,TOK-102,0\n"
        b"dave.test@example.test,222-33-4444,TOK-103,1\n"
        b"erin.test@example.test,111-22-3333,TOK-104,0\n"
    )
    ver_u = manager.ingest_bytes(unusual_csv, filename="unusual.csv").version_record
    assert ver_u is not None
    prof_u = DatasetProfiler().profile_dataset(
        manager, dataset_id=ver_u.dataset_id, version_id=ver_u.version_id, target_column="y"
    )
    rep_u, _ = detect_sensitive_fields(
        manager,
        dataset_id=ver_u.dataset_id,
        version_id=ver_u.version_id,
        profile=prof_u,
        settings=PrivacySettings(custom_sensitive_value_regexes=(r"^TOK-\d{3}$",)),
    )
    methods_by_col = {(f.column_name, f.category, f.method) for f in rep_u.findings}
    assert (
        "col_alpha",
        SensitiveCategory.DIRECT_IDENTIFIER,
        DetectionMethod.VALUE_REGEX,
    ) in methods_by_col
    assert (
        "col_beta",
        SensitiveCategory.IDENTITY_DOCUMENT,
        DetectionMethod.VALUE_REGEX,
    ) in methods_by_col
    assert (
        "custom_secret_col",
        SensitiveCategory.USER_DEFINED,
        DetectionMethod.CUSTOM_RULE,
    ) in methods_by_col

    # Clean numeric/low-cardinality dataset yields no value-based PII findings.
    ver_c = manager.ingest_local_path(synthetic_classification_csv).version_record
    assert ver_c is not None
    prof_c = DatasetProfiler().profile_dataset(
        manager, dataset_id=ver_c.dataset_id, version_id=ver_c.version_id, target_column="churn"
    )
    rep_c, _ = detect_sensitive_fields(
        manager, dataset_id=ver_c.dataset_id, version_id=ver_c.version_id, profile=prof_c
    )
    assert rep_c.findings == ()
