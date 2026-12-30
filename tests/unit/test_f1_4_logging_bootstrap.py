"""Tests for F1.4 — Safe application logging and foundational bootstrap (XIV-8)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from agentic_automl.config import (
    REDACTED_VALUE,
    AppEnvironment,
    ConfigurationError,
    LogFormat,
    LogLevel,
    ManagedWorkspace,
    WorkspaceArea,
    WorkspacePathError,
    bootstrap_application,
    configure_logging,
    create_test_settings,
)


def test_configure_logging_text_json_and_idempotency(tmp_path: Path) -> None:
    ws = ManagedWorkspace(tmp_path / "ws")
    ws.ensure_root()

    stream = io.StringIO()
    cfg_text = create_test_settings(
        tmp_path,
        app_overrides={"log_level": LogLevel.DEBUG, "log_format": LogFormat.TEXT},
    )
    logger = configure_logging(
        cfg_text.app, ws, stream=stream, logger_name="agentic_automl.test_fmt"
    )
    # Calling configure_logging again must replace previous managed handlers, not duplicate output.
    stream_2 = io.StringIO()
    logger = configure_logging(
        cfg_text.app, ws, stream=stream_2, logger_name="agentic_automl.test_fmt"
    )
    logger.info("hello text", extra={"run_id": "run-001"})

    assert stream.getvalue() == ""
    text_out = stream_2.getvalue().strip()
    assert "INFO" in text_out
    assert "[run_id=run-001]" in text_out
    assert "hello text" in text_out

    json_stream = io.StringIO()
    cfg_json = create_test_settings(
        tmp_path,
        app_overrides={"log_level": LogLevel.INFO, "log_format": LogFormat.JSON},
    )
    logger = configure_logging(
        cfg_json.app, ws, stream=json_stream, logger_name="agentic_automl.test_fmt"
    )
    logger.info("hello json", extra={"correlation_id": "corr-99"})
    payload = json.loads(json_stream.getvalue().strip())
    assert payload["level"] == "INFO"
    assert payload["correlation_id"] == "corr-99"
    assert payload["message"] == "hello json"


def test_logging_redacts_sensitive_patterns_and_extras(tmp_path: Path) -> None:
    ws = ManagedWorkspace(tmp_path / "ws")
    ws.ensure_root()
    stream = io.StringIO()
    cfg = create_test_settings(tmp_path)
    logger = configure_logging(
        cfg.app,
        ws,
        stream=stream,
        logger_name="agentic_automl.test_redact",
        explicit_secrets=("my-raw-secret-999",),
    )

    logger.warning(
        "Auth failed: password=my_pw token=tok123 api_key=key456 "
        "Bearer abc.def.ghi my-raw-secret-999",
        extra={"api_token": "hidden_extra"},
    )
    logger.warning("Mapping arg %s", {"secret": "hidden_dict_val", "safe": "visible"})

    output = stream.getvalue()
    leaked_values = (
        "my_pw",
        "tok123",
        "key456",
        "abc.def.ghi",
        "my-raw-secret-999",
        "hidden_dict_val",
    )
    for leaked in leaked_values:
        assert leaked not in output
    assert REDACTED_VALUE in output
    assert "visible" in output


def test_file_logging_writes_inside_workspace_logs_area(tmp_path: Path) -> None:
    stream = io.StringIO()
    ctx = bootstrap_application(
        env_file=None,
        environment=AppEnvironment.TESTING,
        app_overrides={
            "workspace_root": tmp_path / "ws",
            "log_to_file": True,
            "log_file_name": "boot.log",
        },
        log_stream=stream,
        logger_name="agentic_automl.test_file_boot",
    )

    log_file = ctx.workspace.area_path(WorkspaceArea.LOGS) / "boot.log"
    assert log_file.is_file()
    content = log_file.read_text(encoding="utf-8")
    assert "Foundational bootstrap completed" in content


def test_bootstrap_fails_early_on_invalid_config_or_blocked_workspace(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        bootstrap_application(
            env_file=None,
            environment=AppEnvironment.TESTING,
            app_overrides={"workspace_root": tmp_path / "ws", "log_level": "BAD"},
            logger_name="agentic_automl.test_fail_cfg",
        )

    blocker = tmp_path / "blocked_ws"
    blocker.write_text("file blocking directory creation", encoding="utf-8")
    with pytest.raises(WorkspacePathError):
        bootstrap_application(
            env_file=None,
            environment=AppEnvironment.TESTING,
            app_overrides={"workspace_root": blocker},
            logger_name="agentic_automl.test_fail_ws",
        )
