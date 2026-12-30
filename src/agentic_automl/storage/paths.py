"""Workspace-confined safe path resolution, symlink/junction checks, and permissions (ST1.1)."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from agentic_automl.config import ManagedWorkspace, WorkspaceArea, WorkspacePathError
from agentic_automl.contracts import ErrorCategory
from agentic_automl.contracts.metadata import validate_safe_logical_locator
from agentic_automl.storage.outcomes import (
    StorageError,
    StorageErrorCode,
    StorageOperationStatus,
    StorageOutcome,
    classify_os_error,
    make_storage_error,
)


def _is_link_or_junction(path: Path) -> bool:
    """Return True if path is a symlink or a Windows directory junction/reparse point."""
    try:
        if os.path.islink(path):
            return True
        isjunction_fn = getattr(os.path, "isjunction", None)
        if callable(isjunction_fn) and isjunction_fn(path):
            return True
        if os.name == "nt":
            st = os.lstat(path)
            reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
            file_attrs = getattr(st, "st_file_attributes", 0)
            if bool(file_attrs & reparse_flag):
                return True
    except OSError:
        return False
    return False


def _boundary_for(workspace: ManagedWorkspace, area: WorkspaceArea | None) -> Path:
    try:
        return workspace.area_path(area) if area is not None else workspace.root
    except WorkspacePathError as exc:
        raise StorageError(
            make_storage_error(
                StorageErrorCode.PATH_ESCAPE,
                "Configured workspace boundary could not be resolved safely",
                category=ErrorCategory.VALIDATION,
            )
        ) from exc


def _lexical_relative_parts(boundary: Path, candidate: Path) -> tuple[str, ...]:
    """Compute relative path segments lexically without resolving symlinks first."""
    try:
        rel = candidate.relative_to(boundary)
    except ValueError:
        try:
            rel = candidate.relative_to(boundary.resolve(strict=False))
        except ValueError as exc:
            raise StorageError(
                make_storage_error(
                    StorageErrorCode.PATH_ESCAPE,
                    "Target path is outside the managed workspace boundary",
                    category=ErrorCategory.VALIDATION,
                )
            ) from exc
    return rel.parts


def _check_no_link_escape(
    boundary: Path,
    lexical_candidate: Path,
    *,
    allow_symlinks: bool,
) -> None:
    """Reject symlinks/junctions that violate confinement or policy along the path."""
    rel_parts = _lexical_relative_parts(boundary, lexical_candidate)
    current = boundary
    for part in rel_parts:
        current = current / part
        if _is_link_or_junction(current):
            if not allow_symlinks:
                raise StorageError(
                    make_storage_error(
                        StorageErrorCode.PATH_ESCAPE,
                        "Symlinks and directory junctions are not allowed inside managed storage",
                        category=ErrorCategory.VALIDATION,
                    )
                )
            try:
                raw_target = Path(os.readlink(current))
                resolved_target = (
                    raw_target if raw_target.is_absolute() else current.parent / raw_target
                ).resolve(strict=False)
            except OSError as exc:
                raise StorageError(
                    make_storage_error(
                        StorageErrorCode.PATH_ESCAPE,
                        "Symlink target could not be verified inside workspace boundary",
                        category=ErrorCategory.VALIDATION,
                    )
                ) from exc
            if not resolved_target.is_relative_to(boundary):
                raise StorageError(
                    make_storage_error(
                        StorageErrorCode.PATH_ESCAPE,
                        "Symlink target escapes the managed workspace boundary",
                        category=ErrorCategory.VALIDATION,
                    )
                )

    resolved_final = lexical_candidate.resolve(strict=False)
    if not resolved_final.is_relative_to(boundary):
        raise StorageError(
            make_storage_error(
                StorageErrorCode.PATH_ESCAPE,
                "Resolved path escapes the managed workspace boundary",
                category=ErrorCategory.VALIDATION,
            )
        )


def to_logical_locator(workspace: ManagedWorkspace, path: Path) -> str:
    """Convert an in-workspace Path into an F3-safe relative forward-slash locator."""
    resolved = path.resolve(strict=False)
    if not resolved.is_relative_to(workspace.root):
        raise StorageError(
            make_storage_error(
                StorageErrorCode.PATH_ESCAPE,
                "Cannot derive logical locator for path outside workspace root",
                category=ErrorCategory.VALIDATION,
            )
        )
    rel = resolved.relative_to(workspace.root).as_posix()
    if rel in {"", "."}:
        raise StorageError(
            make_storage_error(
                StorageErrorCode.PATH_ESCAPE,
                "Workspace root itself does not have a child logical locator",
                category=ErrorCategory.VALIDATION,
            )
        )
    try:
        return validate_safe_logical_locator(rel)
    except ValueError as exc:
        raise StorageError(
            make_storage_error(
                StorageErrorCode.INVALID_ARGUMENT,
                "Managed path segment contains characters outside safe logical locator rules",
                category=ErrorCategory.VALIDATION,
            )
        ) from exc


def resolve_safe_path(
    workspace: ManagedWorkspace,
    *parts: str | Path,
    area: WorkspaceArea | None = None,
    must_exist: bool = False,
    allow_symlinks: bool = False,
) -> Path:
    """Resolve relative segments under F1 workspace/area with symlink & junction checks."""
    boundary = _boundary_for(workspace, area)
    try:
        resolved = workspace.resolve_path(*parts, area=area, must_exist=False)
    except WorkspacePathError as exc:
        raise StorageError(
            make_storage_error(
                StorageErrorCode.PATH_ESCAPE,
                "Managed path segment failed workspace confinement validation",
                category=ErrorCategory.VALIDATION,
            )
        ) from exc

    lexical_candidate = boundary.joinpath(*(Path(os.fspath(p)) for p in parts))
    _check_no_link_escape(boundary, lexical_candidate, allow_symlinks=allow_symlinks)

    if must_exist and not resolved.exists():
        raise StorageError(
            make_storage_error(
                StorageErrorCode.PATH_UNAVAILABLE,
                "Required managed storage path does not exist",
                category=ErrorCategory.PERSISTENCE,
            )
        )
    return resolved


def validate_managed_path(
    workspace: ManagedWorkspace,
    target: Path | str,
    *,
    area: WorkspaceArea | None = None,
    must_exist: bool = False,
    allow_symlinks: bool = False,
    reject_boundary_root: bool = False,
) -> Path:
    """Validate a relative or already-in-workspace path strictly within boundary."""
    try:
        raw = os.fspath(target)
    except TypeError as exc:
        raise StorageError(
            make_storage_error(
                StorageErrorCode.INVALID_ARGUMENT,
                f"Invalid path argument type: {type(target).__name__}",
                category=ErrorCategory.VALIDATION,
            )
        ) from exc

    if not isinstance(raw, str) or not raw.strip():
        raise StorageError(
            make_storage_error(
                StorageErrorCode.INVALID_ARGUMENT,
                "Target path must be a non-empty string or Path",
                category=ErrorCategory.VALIDATION,
            )
        )
    if "\x00" in raw:
        raise StorageError(
            make_storage_error(
                StorageErrorCode.PATH_ESCAPE,
                "Target path must not contain NUL bytes",
                category=ErrorCategory.VALIDATION,
            )
        )

    cleaned = raw.strip()
    candidate = Path(cleaned)
    if ".." in candidate.parts:
        raise StorageError(
            make_storage_error(
                StorageErrorCode.PATH_ESCAPE,
                "Parent-directory traversal ('..') is not allowed in managed paths",
                category=ErrorCategory.VALIDATION,
            )
        )

    boundary = _boundary_for(workspace, area)
    is_anchored = (
        cleaned.startswith(("\\\\", "//", "\\", "/"))
        or candidate.is_absolute()
        or bool(candidate.drive)
    )

    if not is_anchored:
        resolved = resolve_safe_path(
            workspace,
            candidate,
            area=area,
            must_exist=False,
            allow_symlinks=allow_symlinks,
        )
    else:
        lexical_abs = Path(os.path.abspath(os.path.expanduser(cleaned)))
        _check_no_link_escape(boundary, lexical_abs, allow_symlinks=allow_symlinks)
        resolved = lexical_abs.resolve(strict=False)

    if reject_boundary_root and resolved == boundary:
        raise StorageError(
            make_storage_error(
                StorageErrorCode.PATH_ESCAPE,
                "Operation cannot target the workspace or area boundary directory",
                category=ErrorCategory.VALIDATION,
            )
        )

    if must_exist and not resolved.exists():
        raise StorageError(
            make_storage_error(
                StorageErrorCode.PATH_UNAVAILABLE,
                "Required managed storage path does not exist",
                category=ErrorCategory.PERSISTENCE,
            )
        )
    return resolved


def apply_owner_only_permissions(path: Path, *, is_directory: bool = False) -> tuple[bool, str]:
    """Apply restrictive OS permissions where supported and report actual guarantees."""
    if os.name == "posix":
        mode = 0o700 if is_directory else 0o600
        os.chmod(path, mode)
        return (
            True,
            "POSIX owner-only mode applied (not encryption; privileged host users still have "
            "access)",
        )
    return (
        False,
        "Windows relies on user-account NTFS ACLs; POSIX mode bits are not enforced and "
        "permissions are not encryption",
    )


def ensure_directory(
    workspace: ManagedWorkspace,
    *parts: str | Path,
    area: WorkspaceArea | None = None,
    restricted_permissions: bool = False,
) -> StorageOutcome:
    """Create a managed directory safely inside the configured workspace or area."""
    target = resolve_safe_path(workspace, *parts, area=area, must_exist=False)
    logical_target = to_logical_locator(workspace, target)

    if target.exists() and not target.is_dir():
        return StorageOutcome(
            operation="ensure_directory",
            status=StorageOperationStatus.FAILED,
            logical_target=logical_target,
            attempts=1,
            error=make_storage_error(
                StorageErrorCode.PATH_UNAVAILABLE,
                "Cannot create directory because a non-directory file exists at target",
                category=ErrorCategory.PERSISTENCE,
                details={"logical_target": logical_target},
            ),
        )

    already_existed = target.is_dir()
    details: dict[str, object] = {"already_existed": already_existed}
    try:
        target.mkdir(parents=True, exist_ok=True)
        if restricted_permissions:
            applied, note = apply_owner_only_permissions(target, is_directory=True)
            details["permissions_applied"] = applied
            details["permissions_note"] = note
    except OSError as exc:
        return StorageOutcome(
            operation="ensure_directory",
            status=StorageOperationStatus.FAILED,
            logical_target=logical_target,
            attempts=1,
            error=classify_os_error(
                exc,
                operation="ensure_directory",
                logical_target=logical_target,
            ),
        )

    return StorageOutcome(
        operation="ensure_directory",
        status=(
            StorageOperationStatus.NO_OP
            if already_existed and not restricted_permissions
            else StorageOperationStatus.SUCCEEDED
        ),
        logical_target=logical_target,
        attempts=1,
        details=details,
    )
