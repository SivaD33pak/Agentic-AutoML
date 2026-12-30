"""Bounded, idempotent, unrelated-file-safe deletion helpers (ST1.1)."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path

from agentic_automl.config import ManagedWorkspace, WorkspaceArea
from agentic_automl.contracts import ErrorCategory, ErrorInfo
from agentic_automl.storage.outcomes import (
    RetryPolicy,
    StorageErrorCode,
    StorageOperationStatus,
    StorageOutcome,
    classify_os_error,
    make_storage_error,
    run_with_bounded_retry,
)
from agentic_automl.storage.paths import (
    _is_link_or_junction,
    to_logical_locator,
    validate_managed_path,
)

_PROTECTED_AREA_NAMES = frozenset(area.value for area in WorkspaceArea)


def safe_delete_file(
    workspace: ManagedWorkspace,
    target: Path | str,
    *,
    area: WorkspaceArea | None = None,
    missing_ok: bool = True,
    retry_policy: RetryPolicy | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> StorageOutcome:
    """Safely delete one managed workspace file with bounded retries and no false success."""
    resolved = validate_managed_path(
        workspace,
        target,
        area=area,
        must_exist=False,
        allow_symlinks=False,
        reject_boundary_root=True,
    )
    logical_target = to_logical_locator(workspace, resolved)

    if not resolved.exists() and not _is_link_or_junction(resolved):
        if missing_ok:
            return StorageOutcome(
                operation="safe_delete_file",
                status=StorageOperationStatus.NO_OP,
                logical_target=logical_target,
                attempts=0,
                details={"already_absent": True},
            )
        return StorageOutcome(
            operation="safe_delete_file",
            status=StorageOperationStatus.FAILED,
            logical_target=logical_target,
            attempts=1,
            error=make_storage_error(
                StorageErrorCode.PATH_UNAVAILABLE,
                "Cannot delete missing file when missing_ok=False",
                category=ErrorCategory.PERSISTENCE,
                details={"logical_target": logical_target},
            ),
        )

    if resolved.is_dir():
        return StorageOutcome(
            operation="safe_delete_file",
            status=StorageOperationStatus.FAILED,
            logical_target=logical_target,
            attempts=1,
            error=make_storage_error(
                StorageErrorCode.PATH_UNAVAILABLE,
                "safe_delete_file cannot delete a directory",
                category=ErrorCategory.PERSISTENCE,
                details={"logical_target": logical_target},
            ),
        )

    _, attempts, err = run_with_bounded_retry(
        lambda: resolved.unlink(),
        operation="safe_delete_file",
        policy=retry_policy,
        logical_target=logical_target,
        sleep_fn=sleep_fn,
    )
    if err is not None:
        return StorageOutcome(
            operation="safe_delete_file",
            status=StorageOperationStatus.FAILED,
            logical_target=logical_target,
            attempts=attempts,
            error=err,
        )

    if resolved.exists():
        return StorageOutcome(
            operation="safe_delete_file",
            status=StorageOperationStatus.FAILED,
            logical_target=logical_target,
            attempts=attempts,
            error=make_storage_error(
                StorageErrorCode.IO_FAILURE,
                "Target file still exists after unlink completed",
                category=ErrorCategory.PERSISTENCE,
                details={"logical_target": logical_target},
            ),
        )

    return StorageOutcome(
        operation="safe_delete_file",
        status=StorageOperationStatus.SUCCEEDED,
        logical_target=logical_target,
        attempts=attempts,
        details={"already_absent": False},
    )


def _scan_bottom_up_no_follow(root: Path) -> tuple[list[Path], list[Path]]:
    """Collect (files, dirs) bottom-up inside root, rejecting any symlink or junction."""
    files: list[Path] = []
    dirs: list[Path] = []
    with os.scandir(root) as entries:
        for entry in entries:
            entry_path = Path(entry.path)
            if _is_link_or_junction(entry_path):
                raise PermissionError("Symlink or junction encountered inside cleanup target")
            if entry.is_dir(follow_symlinks=False):
                sub_files, sub_dirs = _scan_bottom_up_no_follow(entry_path)
                files.extend(sub_files)
                dirs.extend(sub_dirs)
            else:
                files.append(entry_path)
    dirs.append(root)
    return files, dirs


def safe_delete_directory(
    workspace: ManagedWorkspace,
    target: Path | str,
    *,
    area: WorkspaceArea | None = None,
    missing_ok: bool = True,
    require_empty: bool = False,
    retry_policy: RetryPolicy | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> StorageOutcome:
    """Safely delete a managed subdirectory tree without crossing links or sibling roots."""
    resolved = validate_managed_path(
        workspace,
        target,
        area=area,
        must_exist=False,
        allow_symlinks=False,
        reject_boundary_root=True,
    )
    logical_target = to_logical_locator(workspace, resolved)
    if resolved.parent == workspace.root and resolved.name in _PROTECTED_AREA_NAMES:
        return StorageOutcome(
            operation="safe_delete_directory",
            status=StorageOperationStatus.FAILED,
            logical_target=logical_target,
            attempts=1,
            error=make_storage_error(
                StorageErrorCode.PATH_ESCAPE,
                "Refusing to delete a top-level workspace area root directory",
                category=ErrorCategory.VALIDATION,
                details={"logical_target": logical_target},
            ),
        )

    if not resolved.exists() and not _is_link_or_junction(resolved):
        if missing_ok:
            return StorageOutcome(
                operation="safe_delete_directory",
                status=StorageOperationStatus.NO_OP,
                logical_target=logical_target,
                attempts=0,
                details={"already_absent": True, "removed_files": 0, "removed_dirs": 0},
            )
        return StorageOutcome(
            operation="safe_delete_directory",
            status=StorageOperationStatus.FAILED,
            logical_target=logical_target,
            attempts=1,
            error=make_storage_error(
                StorageErrorCode.PATH_UNAVAILABLE,
                "Cannot delete missing directory when missing_ok=False",
                category=ErrorCategory.PERSISTENCE,
                details={"logical_target": logical_target},
            ),
        )

    if not resolved.is_dir():
        return StorageOutcome(
            operation="safe_delete_directory",
            status=StorageOperationStatus.FAILED,
            logical_target=logical_target,
            attempts=1,
            error=make_storage_error(
                StorageErrorCode.PATH_UNAVAILABLE,
                "Target path for safe_delete_directory is not a directory",
                category=ErrorCategory.PERSISTENCE,
                details={"logical_target": logical_target},
            ),
        )

    if require_empty:
        try:
            with os.scandir(resolved) as entries:
                has_entries = next(entries, None) is not None
        except OSError as exc:
            return StorageOutcome(
                operation="safe_delete_directory",
                status=StorageOperationStatus.FAILED,
                logical_target=logical_target,
                attempts=1,
                error=classify_os_error(
                    exc, operation="safe_delete_directory", logical_target=logical_target
                ),
            )
        if has_entries:
            return StorageOutcome(
                operation="safe_delete_directory",
                status=StorageOperationStatus.FAILED,
                logical_target=logical_target,
                attempts=1,
                error=make_storage_error(
                    StorageErrorCode.IO_FAILURE,
                    "Directory is not empty and require_empty=True",
                    category=ErrorCategory.PERSISTENCE,
                    details={"logical_target": logical_target},
                ),
            )

    try:
        files_to_remove, dirs_to_remove = _scan_bottom_up_no_follow(resolved)
    except PermissionError:
        return StorageOutcome(
            operation="safe_delete_directory",
            status=StorageOperationStatus.FAILED,
            logical_target=logical_target,
            attempts=1,
            error=make_storage_error(
                StorageErrorCode.PATH_ESCAPE,
                "Directory cleanup aborted because a symlink or junction was found inside target",
                category=ErrorCategory.VALIDATION,
                details={"logical_target": logical_target},
            ),
        )
    except OSError as exc:
        return StorageOutcome(
            operation="safe_delete_directory",
            status=StorageOperationStatus.FAILED,
            logical_target=logical_target,
            attempts=1,
            error=classify_os_error(
                exc, operation="safe_delete_directory", logical_target=logical_target
            ),
        )

    removed_files = 0
    removed_dirs = 0
    failed_entries = 0
    total_attempts = 0
    first_error: ErrorInfo | None = None

    for file_path in files_to_remove:
        _, attempts, err = run_with_bounded_retry(
            lambda p=file_path: p.unlink(),
            operation="safe_delete_directory_file",
            policy=retry_policy,
            logical_target=to_logical_locator(workspace, file_path),
            sleep_fn=sleep_fn,
        )
        total_attempts += attempts
        if err is not None:
            failed_entries += 1
            if first_error is None:
                first_error = err
        else:
            removed_files += 1

    for dir_path in dirs_to_remove:
        _, attempts, err = run_with_bounded_retry(
            lambda p=dir_path: p.rmdir(),
            operation="safe_delete_directory_rmdir",
            policy=retry_policy,
            logical_target=to_logical_locator(workspace, dir_path),
            sleep_fn=sleep_fn,
        )
        total_attempts += attempts
        if err is not None:
            failed_entries += 1
            if first_error is None:
                first_error = err
        else:
            removed_dirs += 1

    details = {
        "removed_files": removed_files,
        "removed_dirs": removed_dirs,
        "failed_entries": failed_entries,
    }
    if failed_entries > 0 or resolved.exists():
        if first_error is None:
            first_error = make_storage_error(
                StorageErrorCode.IO_FAILURE,
                "Target directory still exists after bounded cleanup",
                category=ErrorCategory.PERSISTENCE,
                details={"logical_target": logical_target},
            )
        return StorageOutcome(
            operation="safe_delete_directory",
            status=StorageOperationStatus.FAILED,
            logical_target=logical_target,
            attempts=total_attempts,
            details=details,
            error=first_error,
        )

    return StorageOutcome(
        operation="safe_delete_directory",
        status=StorageOperationStatus.SUCCEEDED,
        logical_target=logical_target,
        attempts=total_attempts,
        details=details,
    )
