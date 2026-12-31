"""Low-level durable JSON state recovery, journal primitives & OS process probes (ST1.2/ST1.3).

Platform & Security Limitations:
- ``check_process_alive`` inspects local OS process visibility only. On both Windows and
  POSIX, access permissions (``PermissionError`` / ``ERROR_ACCESS_DENIED``) or PID reuse
  mean a PID probe can return ``None`` (ambiguous) and never proves sandbox container
  cleanup on its own. Authoritative run/execution lifecycle evidence remains with A1/P4.
- ``save_json_state`` provides single-file atomic replacement via ST1.1 ``atomic_write_text``
  where supported; it is NOT a multi-file or cross-domain transaction.
"""

from __future__ import annotations

import ctypes
import json
import os
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agentic_automl.config import ManagedWorkspace, WorkspaceArea
from agentic_automl.contracts import ErrorCategory, ErrorInfo, UtcDatetime, utc_now
from agentic_automl.storage.atomic import (
    atomic_write_text,
    cleanup_interrupted_temp_files,
)
from agentic_automl.storage.outcomes import (
    RetryPolicy,
    StorageErrorCode,
    StorageOutcome,
    classify_os_error,
    make_storage_error,
)
from agentic_automl.storage.paths import to_logical_locator, validate_managed_path

_WIN_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_WIN_STILL_ACTIVE = 259
_WIN_ERROR_ACCESS_DENIED = 5
_WIN_ERROR_INVALID_PARAMETER = 87


class JournalStepStatus(StrEnum):
    """Domain-agnostic status for one step in a durable multi-step recovery journal."""

    PENDING = "pending"
    CONFIRMED = "confirmed"
    FAILED = "failed"
    SKIPPED = "skipped"


class JournalStepRecord(BaseModel):
    """Reusable low-level durable journal step record consumed by domain orchestrators."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    step_key: str = Field(min_length=2, max_length=128)
    owner_domain: str = Field(min_length=2, max_length=32)
    status: JournalStepStatus = JournalStepStatus.PENDING
    retry_count: int = Field(default=0, ge=0)
    reason: str | None = Field(default=None, max_length=512)
    updated_at: UtcDatetime = Field(default_factory=utc_now)


class JsonStateLoadResult(BaseModel):
    """Structured outcome of loading a persisted JSON state file with temp-file recovery."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exists: bool
    data: Any | None = None
    recovered_temp_files: int = Field(default=0, ge=0)
    error: ErrorInfo | None = None

    @property
    def ok(self) -> bool:
        """Return True when loading succeeded or the state file does not exist yet."""
        return self.error is None


def load_json_state(
    workspace: ManagedWorkspace,
    rel_path: Path | str,
    *,
    area: WorkspaceArea | None = None,
    cleanup_temp_files: bool = True,
    retry_policy: RetryPolicy | None = None,
) -> JsonStateLoadResult:
    """Safely load a managed JSON state file, cleaning interrupted ST1 temp files first.

    Never silently returns empty data when an existing state file is corrupt or unreadable;
    returns ``StorageErrorCode.CORRUPTION_DETECTED`` or classified OS error instead.
    """
    resolved = validate_managed_path(
        workspace,
        rel_path,
        area=area,
        must_exist=False,
        allow_symlinks=False,
        reject_boundary_root=True,
    )
    logical_target = to_logical_locator(workspace, resolved)

    recovered_count = 0
    if cleanup_temp_files and resolved.parent.is_dir():
        cleanup_out = cleanup_interrupted_temp_files(
            workspace,
            resolved.parent,
            area=area,
            recursive=False,
            retry_policy=retry_policy,
        )
        raw_removed = cleanup_out.details.get("removed_count", 0)
        if isinstance(raw_removed, int):
            recovered_count = raw_removed

    if not resolved.exists():
        return JsonStateLoadResult(
            exists=False,
            data=None,
            recovered_temp_files=recovered_count,
        )

    if resolved.is_dir():
        return JsonStateLoadResult(
            exists=True,
            data=None,
            recovered_temp_files=recovered_count,
            error=make_storage_error(
                StorageErrorCode.PATH_UNAVAILABLE,
                "Target JSON state path points to a directory rather than a file",
                category=ErrorCategory.PERSISTENCE,
                details={"logical_target": logical_target},
            ),
        )

    try:
        raw_text = resolved.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return JsonStateLoadResult(
            exists=True,
            data=None,
            recovered_temp_files=recovered_count,
            error=make_storage_error(
                StorageErrorCode.CORRUPTION_DETECTED,
                "Persisted JSON state file contains invalid UTF-8 bytes",
                category=ErrorCategory.PERSISTENCE,
                details={
                    "logical_target": logical_target,
                    "error_type": type(exc).__name__,
                },
            ),
        )
    except OSError as exc:
        return JsonStateLoadResult(
            exists=True,
            data=None,
            recovered_temp_files=recovered_count,
            error=classify_os_error(
                exc,
                operation="load_json_state",
                logical_target=logical_target,
            ),
        )

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return JsonStateLoadResult(
            exists=True,
            data=None,
            recovered_temp_files=recovered_count,
            error=make_storage_error(
                StorageErrorCode.CORRUPTION_DETECTED,
                "Persisted JSON state file is corrupt and could not be decoded",
                category=ErrorCategory.PERSISTENCE,
                details={
                    "logical_target": logical_target,
                    "error_type": type(exc).__name__,
                    "line": exc.lineno,
                },
            ),
        )

    return JsonStateLoadResult(
        exists=True,
        data=parsed,
        recovered_temp_files=recovered_count,
    )


def save_json_state(
    workspace: ManagedWorkspace,
    rel_path: Path | str,
    payload: Any,
    *,
    area: WorkspaceArea | None = None,
    restricted_permissions: bool = False,
    retry_policy: RetryPolicy | None = None,
) -> StorageOutcome:
    """Persist JSON-serializable state atomically (single-file) via ST1.1 ``atomic_write_text``."""
    serialized = json.dumps(payload, indent=2, sort_keys=True)
    return atomic_write_text(
        workspace,
        rel_path,
        serialized,
        area=area,
        restricted_permissions=restricted_permissions,
        retry_policy=retry_policy,
    )


def check_process_alive(pid: int) -> bool | None:
    """Check whether a local OS PID appears alive, returning ``None`` if ambiguous.

    Returns:
    - ``True`` if the process appears active.
    - ``False`` if ``pid <= 0`` or the OS reports the process does not exist / exited.
    - ``None`` if permission limits or unsupported platform behavior make liveness ambiguous.
    """
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    if pid == os.getpid():
        return True

    if os.name == "nt":
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            handle = kernel32.OpenProcess(_WIN_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                last_err = ctypes.get_last_error()
                if last_err == _WIN_ERROR_INVALID_PARAMETER:
                    return False
                if last_err == _WIN_ERROR_ACCESS_DENIED:
                    return None
                return None
            try:
                exit_code = ctypes.c_ulong()
                if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return None
                return exit_code.value == _WIN_STILL_ACTIVE
            finally:
                kernel32.CloseHandle(handle)
        except OSError:
            return None

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return None
    except OSError:
        return None
    return True
