"""Tests for F1.3 — Managed workspace and isolated environment conventions (XIV-7)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from agentic_automl.config import (
    AppEnvironment,
    ManagedWorkspace,
    WorkspaceArea,
    WorkspacePathError,
    create_test_settings,
)


def test_workspace_areas_are_created_incrementally(tmp_path: Path) -> None:
    ws = ManagedWorkspace(tmp_path / "managed_ws")
    ws.ensure_root()

    assert ws.root.is_dir()
    for area in WorkspaceArea:
        assert not ws.area_path(area).exists()

    logs_dir = ws.ensure_area(WorkspaceArea.LOGS)
    assert logs_dir.is_dir()
    assert logs_dir == ws.root / "logs"
    assert not ws.area_path(WorkspaceArea.DATASETS).exists()


def test_resolve_path_allows_valid_relative_paths(isolated_workspace: ManagedWorkspace) -> None:
    resolved = isolated_workspace.resolve_path("run_001", "metrics.json", area=WorkspaceArea.LOGS)
    assert resolved == isolated_workspace.area_path(WorkspaceArea.LOGS) / "run_001" / "metrics.json"
    assert resolved.is_relative_to(isolated_workspace.root)

    existing_dir = isolated_workspace.ensure_area(WorkspaceArea.TEMP)
    target = existing_dir / "probe.txt"
    target.write_text("ok", encoding="utf-8")
    assert (
        isolated_workspace.resolve_path("probe.txt", area=WorkspaceArea.TEMP, must_exist=True)
        == target.resolve()
    )


@pytest.mark.parametrize(
    "bad_segment",
    [
        "",
        "   ",
        "bad\x00name",
        "..",
        "../outside",
        "nested/../../outside",
        "/etc/passwd",
        "\\Windows\\System32",
        "\\\\server\\share\\file",
        "C:\\temp\\escape.txt",
        "C:relative_drive.txt",
    ],
)
def test_resolve_path_rejects_unsafe_or_escaping_segments(
    isolated_workspace: ManagedWorkspace,
    bad_segment: str,
) -> None:
    with pytest.raises(WorkspacePathError):
        isolated_workspace.resolve_path(bad_segment, area=WorkspaceArea.TEMP)


def test_resolve_path_rejects_symlink_escape(
    isolated_workspace: ManagedWorkspace,
    tmp_path: Path,
) -> None:
    outside_dir = tmp_path / "outside_target"
    outside_dir.mkdir()
    temp_area = isolated_workspace.ensure_area(WorkspaceArea.TEMP)
    escape_link = temp_area / "escape_link"

    try:
        os.symlink(outside_dir, escape_link, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"OS denied symlink creation in unprivileged test environment: {exc}")

    with pytest.raises(WorkspacePathError):
        isolated_workspace.resolve_path("escape_link", "secret.txt", area=WorkspaceArea.TEMP)


def test_workspace_rejects_regular_file_as_root(tmp_path: Path) -> None:
    regular_file = tmp_path / "not_a_dir"
    regular_file.write_text("data", encoding="utf-8")

    with pytest.raises(WorkspacePathError):
        ManagedWorkspace(regular_file)


def test_create_test_settings_isolates_from_default_dev_workspace(tmp_path: Path) -> None:
    composed = create_test_settings(tmp_path)
    assert composed.app.environment == AppEnvironment.TESTING
    dev_default = Path("workspace").resolve(strict=False)
    assert composed.app.workspace_root.resolve(strict=False) != dev_default
    assert composed.app.workspace_root.resolve(strict=False).is_relative_to(tmp_path.resolve())
