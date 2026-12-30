"""Shared pytest fixtures ensuring strict isolation from development state (F1.3)."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from agentic_automl.config.logging import LOGGER_NAMESPACE
from agentic_automl.config.workspace import ManagedWorkspace


@pytest.fixture(autouse=True)
def isolated_automl_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """Clear AGENTIC_AUTOML_* env vars and isolate workspace_root per test."""
    for key in list(os.environ):
        if key.upper().startswith("AGENTIC_AUTOML_") or key.upper().startswith("F1TEST_"):
            monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv("AGENTIC_AUTOML_ENVIRONMENT", "testing")
    test_workspace = tmp_path / "test_workspace"
    monkeypatch.setenv("AGENTIC_AUTOML_WORKSPACE_ROOT", str(test_workspace))

    yield test_workspace

    # Close any managed logging handlers so Windows file locks do not block tmp_path cleanup.
    for name in list(logging.Logger.manager.loggerDict):
        if name == LOGGER_NAMESPACE or name.startswith(f"{LOGGER_NAMESPACE}."):
            logger_obj = logging.getLogger(name)
            for handler in list(logger_obj.handlers):
                logger_obj.removeHandler(handler)
                handler.close()


@pytest.fixture
def isolated_workspace(tmp_path: Path) -> ManagedWorkspace:
    """Return an isolated ManagedWorkspace rooted under pytest's tmp_path."""
    ws = ManagedWorkspace(tmp_path / "ws")
    ws.ensure_root()
    return ws
