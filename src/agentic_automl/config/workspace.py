"""Managed workspace root and safe path-resolution conventions (F1.3).

Note: F1 path validation prevents accidental path traversal or escape in
application-managed path helpers. It is NOT a security sandbox; P4 owns
sandbox enforcement, process/filesystem/network restrictions, and cleanup.
"""

from __future__ import annotations

import os
import tempfile
from enum import StrEnum
from pathlib import Path

from agentic_automl.config.errors import WorkspacePathError


class WorkspaceArea(StrEnum):
    """Logical subdirectories under the managed workspace root.

    Directories are created incrementally when requested by owning domains.
    """

    DATASETS = "datasets"
    ARTIFACTS = "artifacts"
    EXPERIMENTS = "experiments"
    LOGS = "logs"
    TEMP = "temp"


class ManagedWorkspace:
    """Resolves and validates paths inside a configured local workspace root."""

    def __init__(self, root: Path | str) -> None:
        raw = os.fspath(root) if isinstance(root, Path) else root
        if not isinstance(raw, str) or not raw.strip():
            raise WorkspacePathError("Workspace root must be a non-empty path")
        if "\x00" in raw:
            raise WorkspacePathError("Workspace root must not contain NUL bytes")

        normalized = Path(raw.strip()).expanduser().resolve(strict=False)
        if normalized.exists() and not normalized.is_dir():
            raise WorkspacePathError(
                f"Configured workspace root exists and is not a directory: {normalized}"
            )
        self._root = normalized

    @property
    def root(self) -> Path:
        """Resolved absolute path to the configured workspace root."""
        return self._root

    def ensure_root(self) -> Path:
        """Create the workspace root if needed and verify it is a writable directory."""
        try:
            self._root.mkdir(parents=True, exist_ok=True)
            if not self._root.is_dir():
                raise WorkspacePathError(
                    f"Workspace root is not a directory: {self._root}"
                )
            with tempfile.NamedTemporaryFile(dir=self._root, prefix=".f1_probe_", delete=True):
                pass
        except OSError as exc:
            raise WorkspacePathError(
                f"Cannot initialize writable workspace root at {self._root}: {exc}"
            ) from exc
        return self._root

    def area_path(self, area: WorkspaceArea) -> Path:
        """Return the resolved path for a logical workspace area without creating it."""
        candidate = (self._root / area.value).resolve(strict=False)
        if not candidate.is_relative_to(self._root):
            raise WorkspacePathError(
                f"Workspace area '{area.value}' resolved outside root: {candidate}"
            )
        return candidate

    def ensure_area(self, area: WorkspaceArea) -> Path:
        """Create the workspace root and requested logical area directory incrementally."""
        self.ensure_root()
        target = self.area_path(area)
        try:
            target.mkdir(parents=True, exist_ok=True)
            if not target.is_dir():
                raise WorkspacePathError(f"Workspace area is not a directory: {target}")
        except OSError as exc:
            raise WorkspacePathError(
                f"Cannot initialize workspace area '{area.value}' at {target}: {exc}"
            ) from exc
        return target

    def resolve_path(
        self,
        *parts: str | Path,
        area: WorkspaceArea | None = None,
        must_exist: bool = False,
    ) -> Path:
        """Resolve relative path segments within the workspace root or a logical area.

        Rejects absolute paths, drive-anchored/UNC paths, traversal segments that
        escape the target boundary, and symlinks pointing outside the boundary.
        """
        if not parts:
            raise WorkspacePathError("At least one relative path segment is required")

        boundary = self.area_path(area) if area is not None else self._root
        rel_segments: list[Path] = []
        for part in parts:
            try:
                raw = os.fspath(part)
            except TypeError as exc:
                raise WorkspacePathError(
                    f"Invalid path segment type: {type(part).__name__}"
                ) from exc

            if not isinstance(raw, str) or not raw.strip():
                raise WorkspacePathError("Path segments must be non-empty strings or Paths")
            if "\x00" in raw:
                raise WorkspacePathError("Path segments must not contain NUL bytes")
            if raw.startswith(("\\\\", "//", "\\", "/")):
                raise WorkspacePathError(f"Absolute or UNC path segment is not allowed: {raw}")

            segment_path = Path(raw)
            if segment_path.is_absolute() or segment_path.drive:
                raise WorkspacePathError(
                    f"Absolute or drive-qualified path segment is not allowed: {raw}"
                )
            if ".." in segment_path.parts:
                raise WorkspacePathError(
                    f"Parent-directory traversal ('..') is not allowed in managed paths: {raw}"
                )
            rel_segments.append(segment_path)

        candidate = boundary.joinpath(*rel_segments)
        resolved = candidate.resolve(strict=False)
        if not resolved.is_relative_to(boundary):
            raise WorkspacePathError(
                f"Resolved path '{resolved}' escapes workspace boundary '{boundary}'"
            )

        if must_exist and not resolved.exists():
            raise WorkspacePathError(f"Required managed path does not exist: {resolved}")

        return resolved
