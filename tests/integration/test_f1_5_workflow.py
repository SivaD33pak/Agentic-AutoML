"""Integration smoke tests for F1.5 — Clean startup, CLI check, and isolation (XIV-9)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_cli_check_succeeds_in_isolated_testing_environment(tmp_path: Path) -> None:
    ws_dir = tmp_path / "cli_workspace"
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("AGENTIC_AUTOML_")}
    env["AGENTIC_AUTOML_ENVIRONMENT"] = "testing"
    env["AGENTIC_AUTOML_WORKSPACE_ROOT"] = str(ws_dir)

    result = subprocess.run(
        [sys.executable, "-m", "agentic_automl", "--check"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "agentic-automl ready" in result.stdout
    assert "environment=testing" in result.stdout
    assert ws_dir.is_dir()
    assert not (REPO_ROOT / "workspace").exists()


def test_cli_check_fails_with_actionable_error_on_invalid_env(tmp_path: Path) -> None:
    ws_dir = tmp_path / "cli_bad_workspace"
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("AGENTIC_AUTOML_")}
    env["AGENTIC_AUTOML_ENVIRONMENT"] = "testing"
    env["AGENTIC_AUTOML_WORKSPACE_ROOT"] = str(ws_dir)
    env["AGENTIC_AUTOML_LOG_LEVEL"] = "NOT_VALID"

    result = subprocess.run(
        [sys.executable, "-m", "agentic_automl", "--check"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert "Startup error:" in result.stderr
    assert "log_level" in result.stderr
