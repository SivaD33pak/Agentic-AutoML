"""Safe temporary-file staging, atomic single-file writes/copies, and recovery (ST1.1)."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import hmac
import io
import os
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

from agentic_automl.config import ManagedWorkspace, WorkspaceArea
from agentic_automl.contracts import ChecksumAlgorithm, ChecksumInfo, ErrorCategory
from agentic_automl.storage.hashing import (
    DEFAULT_HASH_CHUNK_SIZE,
    normalize_checksum,
    sha256_stream,
    validate_chunk_size,
)
from agentic_automl.storage.outcomes import (
    PlatformDurabilityInfo,
    RetryPolicy,
    StorageError,
    StorageErrorCode,
    StorageOperationStatus,
    StorageOutcome,
    classify_os_error,
    make_storage_error,
    run_with_bounded_retry,
)
from agentic_automl.storage.paths import (
    _check_no_link_escape,
    _is_link_or_junction,
    apply_owner_only_permissions,
    to_logical_locator,
    validate_managed_path,
)

TEMP_FILE_PREFIX = ".st1_tmp_"
TEMP_FILE_SUFFIX = ".tmp"


def is_incomplete_temp_file(path: Path | str) -> bool:
    """Return True if a filename matches ST1's incomplete-write staging pattern."""
    name = Path(os.fspath(path)).name
    return name.startswith(TEMP_FILE_PREFIX) and name.endswith(TEMP_FILE_SUFFIX)


def _fsync_file_descriptor(fd: int) -> bool:
    """Flush OS file buffers to disk where supported by the platform/filesystem."""
    try:
        os.fsync(fd)
        return True
    except OSError as exc:
        unsupported = {errno.EINVAL}
        for attr in ("ENOTSUP", "EOPNOTSUPP"):
            val = getattr(errno, attr, None)
            if val is not None:
                unsupported.add(val)
        if exc.errno in unsupported:
            return False
        raise


def _fsync_directory(directory: Path, *, file_fsync_performed: bool) -> tuple[bool, str]:
    """Attempt parent-directory fsync on POSIX and document platform durability honestly."""
    if os.name == "posix":
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        try:
            dir_fd = os.open(directory, flags)
        except OSError:
            return (
                False,
                "POSIX os.replace completed; parent-directory fsync unavailable on this "
                "filesystem; single-file replace is not a multi-file transaction",
            )
        try:
            os.fsync(dir_fd)
        except OSError:
            return (
                False,
                "POSIX os.replace completed; parent-directory fsync unavailable on this "
                "filesystem; single-file replace is not a multi-file transaction",
            )
        finally:
            os.close(dir_fd)
        file_phrase = "file fsync and " if file_fsync_performed else ""
        return (
            True,
            f"POSIX {file_phrase}parent-directory fsync and os.replace completed; "
            "single-file replace is not a multi-file transaction",
        )

    file_phrase = "file fsync and " if file_fsync_performed else ""
    return (
        False,
        f"Windows {file_phrase}os.replace completed; parent-directory fsync is not supported on "
        "Windows and single-file replace is not a multi-file transaction",
    )


def _best_effort_unlink(path: Path | None) -> None:
    if path is None:
        return
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)


def _read_back_verify_temp_file(
    tmp_path: Path,
    *,
    streamed_digest: str,
    streamed_bytes: int,
    chunk_size: int,
    logical_target: str,
) -> StorageOutcome | None:
    """Re-read a closed temp file before replacement to detect silent write corruption."""
    try:
        with tmp_path.open("rb") as verify_handle:
            read_checksum, read_bytes = sha256_stream(verify_handle, chunk_size=chunk_size)
    except OSError as exc:
        return StorageOutcome(
            operation="atomic_write_stream",
            status=StorageOperationStatus.FAILED,
            logical_target=logical_target,
            attempts=1,
            error=classify_os_error(
                exc,
                operation="atomic_write_stream",
                logical_target=logical_target,
            ),
        )

    if read_bytes != streamed_bytes or not hmac.compare_digest(
        read_checksum.digest, streamed_digest
    ):
        return StorageOutcome(
            operation="atomic_write_stream",
            status=StorageOperationStatus.FAILED,
            logical_target=logical_target,
            attempts=1,
            bytes_processed=read_bytes,
            checksum=read_checksum,
            error=make_storage_error(
                StorageErrorCode.CORRUPTION_DETECTED,
                "Staged temporary file failed read-back integrity verification before replace",
                category=ErrorCategory.PERSISTENCE,
                details={
                    "logical_target": logical_target,
                    "bytes_match": read_bytes == streamed_bytes,
                    "digest_match": hmac.compare_digest(read_checksum.digest, streamed_digest),
                },
            ),
        )
    return None


def atomic_write_stream(
    workspace: ManagedWorkspace,
    target: Path | str,
    stream: BinaryIO,
    *,
    area: WorkspaceArea | None = None,
    create_parents: bool = True,
    chunk_size: int = DEFAULT_HASH_CHUNK_SIZE,
    expected_sha256: ChecksumInfo | str | None = None,
    verify_after_write: bool = True,
    restricted_permissions: bool = False,
    retry_policy: RetryPolicy | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    operation: str = "atomic_write_stream",
) -> StorageOutcome:
    """Write a binary stream to a sibling temp file, verify integrity, and atomically replace."""
    valid_chunk = validate_chunk_size(chunk_size)
    expected = normalize_checksum(expected_sha256) if expected_sha256 is not None else None
    dest = validate_managed_path(
        workspace,
        target,
        area=area,
        must_exist=False,
        allow_symlinks=False,
        reject_boundary_root=True,
    )
    if is_incomplete_temp_file(dest):
        raise StorageError(
            make_storage_error(
                StorageErrorCode.INVALID_ARGUMENT,
                "Target filename cannot use the reserved incomplete temporary-file pattern",
                category=ErrorCategory.VALIDATION,
            )
        )

    logical_target = to_logical_locator(workspace, dest)
    if dest.exists() and dest.is_dir():
        return StorageOutcome(
            operation=operation,
            status=StorageOperationStatus.FAILED,
            logical_target=logical_target,
            attempts=1,
            error=make_storage_error(
                StorageErrorCode.PATH_UNAVAILABLE,
                "Cannot write file because a directory exists at target path",
                category=ErrorCategory.PERSISTENCE,
                details={"logical_target": logical_target},
            ),
        )

    parent = dest.parent
    boundary = workspace.area_path(area) if area is not None else workspace.root
    if not parent.exists():
        if not create_parents:
            return StorageOutcome(
                operation=operation,
                status=StorageOperationStatus.FAILED,
                logical_target=logical_target,
                attempts=1,
                error=make_storage_error(
                    StorageErrorCode.PATH_UNAVAILABLE,
                    "Parent directory does not exist and create_parents=False",
                    category=ErrorCategory.PERSISTENCE,
                    details={"logical_target": logical_target},
                ),
            )
        try:
            parent.mkdir(parents=True, exist_ok=True)
            _check_no_link_escape(boundary, parent, allow_symlinks=False)
        except OSError as exc:
            return StorageOutcome(
                operation=operation,
                status=StorageOperationStatus.FAILED,
                logical_target=logical_target,
                attempts=1,
                error=classify_os_error(exc, operation=operation, logical_target=logical_target),
            )
    elif not parent.is_dir():
        return StorageOutcome(
            operation=operation,
            status=StorageOperationStatus.FAILED,
            logical_target=logical_target,
            attempts=1,
            error=make_storage_error(
                StorageErrorCode.PATH_UNAVAILABLE,
                "Parent path exists and is not a directory",
                category=ErrorCategory.PERSISTENCE,
                details={"logical_target": logical_target},
            ),
        )

    tmp_path = parent / f"{TEMP_FILE_PREFIX}{dest.name}.{uuid.uuid4().hex}{TEMP_FILE_SUFFIX}"
    replaced = False
    file_fsync_performed = False
    open_mode = 0o600 if restricted_permissions else 0o644

    try:
        try:
            fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, open_mode)
        except OSError as exc:
            return StorageOutcome(
                operation=operation,
                status=StorageOperationStatus.FAILED,
                logical_target=logical_target,
                attempts=1,
                error=classify_os_error(exc, operation=operation, logical_target=logical_target),
            )

        hasher = hashlib.sha256()
        total_bytes = 0
        try:
            with os.fdopen(fd, "wb") as handle:
                while True:
                    chunk = stream.read(valid_chunk)
                    if not chunk:
                        break
                    handle.write(chunk)
                    hasher.update(chunk)
                    total_bytes += len(chunk)
                handle.flush()
                file_fsync_performed = _fsync_file_descriptor(handle.fileno())
        except OSError as exc:
            return StorageOutcome(
                operation=operation,
                status=StorageOperationStatus.FAILED,
                logical_target=logical_target,
                attempts=1,
                error=classify_os_error(exc, operation=operation, logical_target=logical_target),
            )

        perm_details: dict[str, object] = {}
        if restricted_permissions:
            try:
                applied, note = apply_owner_only_permissions(tmp_path, is_directory=False)
                perm_details["permissions_applied"] = applied
                perm_details["permissions_note"] = note
            except OSError as exc:
                return StorageOutcome(
                    operation=operation,
                    status=StorageOperationStatus.FAILED,
                    logical_target=logical_target,
                    attempts=1,
                    error=classify_os_error(
                        exc, operation=operation, logical_target=logical_target
                    ),
                )

        computed = ChecksumInfo(algorithm=ChecksumAlgorithm.SHA256, digest=hasher.hexdigest())
        if expected is not None and not hmac.compare_digest(computed.digest, expected.digest):
            return StorageOutcome(
                operation=operation,
                status=StorageOperationStatus.FAILED,
                logical_target=logical_target,
                attempts=1,
                bytes_processed=total_bytes,
                checksum=computed,
                error=make_storage_error(
                    StorageErrorCode.INTEGRITY_MISMATCH,
                    "Written stream checksum did not match expected SHA-256 digest",
                    category=ErrorCategory.PERSISTENCE,
                    details={
                        "logical_target": logical_target,
                        "expected_digest_prefix": expected.digest[:12],
                        "actual_digest_prefix": computed.digest[:12],
                    },
                ),
            )

        if verify_after_write:
            verify_failure = _read_back_verify_temp_file(
                tmp_path,
                streamed_digest=computed.digest,
                streamed_bytes=total_bytes,
                chunk_size=valid_chunk,
                logical_target=logical_target,
            )
            if verify_failure is not None:
                return verify_failure.model_copy(update={"operation": operation})

        _, attempts, replace_err = run_with_bounded_retry(
            lambda: os.replace(tmp_path, dest),
            operation="atomic_replace",
            policy=retry_policy,
            logical_target=logical_target,
            sleep_fn=sleep_fn,
        )
        if replace_err is not None:
            return StorageOutcome(
                operation=operation,
                status=StorageOperationStatus.FAILED,
                logical_target=logical_target,
                attempts=attempts,
                bytes_processed=total_bytes,
                checksum=computed,
                error=replace_err,
            )

        replaced = True
        dir_fsync_performed, note = _fsync_directory(
            parent, file_fsync_performed=file_fsync_performed
        )
        durability = PlatformDurabilityInfo(
            platform=os.name,
            file_fsync_performed=file_fsync_performed,
            directory_fsync_performed=dir_fsync_performed,
            atomic_replace_used=True,
            durability_note=note,
        )
        return StorageOutcome(
            operation=operation,
            status=StorageOperationStatus.SUCCEEDED,
            logical_target=logical_target,
            attempts=attempts,
            bytes_processed=total_bytes,
            checksum=computed,
            durability=durability,
            details=perm_details,
        )
    finally:
        if not replaced:
            _best_effort_unlink(tmp_path)


def atomic_write_bytes(
    workspace: ManagedWorkspace,
    target: Path | str,
    data: bytes | bytearray | memoryview,
    *,
    area: WorkspaceArea | None = None,
    create_parents: bool = True,
    chunk_size: int = DEFAULT_HASH_CHUNK_SIZE,
    expected_sha256: ChecksumInfo | str | None = None,
    verify_after_write: bool = True,
    restricted_permissions: bool = False,
    retry_policy: RetryPolicy | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> StorageOutcome:
    """Atomically write an in-memory bytes buffer to a managed workspace file."""
    return atomic_write_stream(
        workspace,
        target,
        io.BytesIO(bytes(data)),
        area=area,
        create_parents=create_parents,
        chunk_size=chunk_size,
        expected_sha256=expected_sha256,
        verify_after_write=verify_after_write,
        restricted_permissions=restricted_permissions,
        retry_policy=retry_policy,
        sleep_fn=sleep_fn,
        operation="atomic_write_bytes",
    )


def atomic_write_text(
    workspace: ManagedWorkspace,
    target: Path | str,
    text: str,
    *,
    encoding: str = "utf-8",
    area: WorkspaceArea | None = None,
    create_parents: bool = True,
    expected_sha256: ChecksumInfo | str | None = None,
    verify_after_write: bool = True,
    restricted_permissions: bool = False,
    retry_policy: RetryPolicy | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> StorageOutcome:
    """Atomically write UTF-8 (or specified encoding) text to a managed workspace file."""
    payload = text.encode(encoding)
    return atomic_write_stream(
        workspace,
        target,
        io.BytesIO(payload),
        area=area,
        create_parents=create_parents,
        expected_sha256=expected_sha256,
        verify_after_write=verify_after_write,
        restricted_permissions=restricted_permissions,
        retry_policy=retry_policy,
        sleep_fn=sleep_fn,
        operation="atomic_write_text",
    )


def _resolve_copy_source(
    workspace: ManagedWorkspace,
    source: Path | str,
    *,
    source_area: WorkspaceArea | None,
    allow_external_source: bool,
) -> Path:
    if not allow_external_source:
        return validate_managed_path(
            workspace,
            source,
            area=source_area,
            must_exist=False,
            allow_symlinks=False,
            reject_boundary_root=True,
        )

    try:
        raw = os.fspath(source)
    except TypeError as exc:
        raise StorageError(
            make_storage_error(
                StorageErrorCode.INVALID_ARGUMENT,
                f"Invalid source path type: {type(source).__name__}",
                category=ErrorCategory.VALIDATION,
            )
        ) from exc

    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        raise StorageError(
            make_storage_error(
                StorageErrorCode.INVALID_ARGUMENT,
                "Source path must be a valid non-empty path without NUL bytes",
                category=ErrorCategory.VALIDATION,
            )
        )
    return Path(raw.strip()).expanduser().resolve(strict=False)


def atomic_copy_file(
    workspace: ManagedWorkspace,
    source: Path | str,
    destination: Path | str,
    *,
    source_area: WorkspaceArea | None = None,
    destination_area: WorkspaceArea | None = None,
    allow_external_source: bool = False,
    create_parents: bool = True,
    chunk_size: int = DEFAULT_HASH_CHUNK_SIZE,
    expected_sha256: ChecksumInfo | str | None = None,
    verify_after_write: bool = True,
    restricted_permissions: bool = False,
    retry_policy: RetryPolicy | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> StorageOutcome:
    """Stream-copy a source file into a managed workspace destination atomically."""
    valid_chunk = validate_chunk_size(chunk_size)
    src_path = _resolve_copy_source(
        workspace,
        source,
        source_area=source_area,
        allow_external_source=allow_external_source,
    )
    dest_path = validate_managed_path(
        workspace,
        destination,
        area=destination_area,
        must_exist=False,
        allow_symlinks=False,
        reject_boundary_root=True,
    )
    dest_locator = to_logical_locator(workspace, dest_path)

    if not src_path.exists() or src_path.is_dir():
        return StorageOutcome(
            operation="atomic_copy_file",
            status=StorageOperationStatus.FAILED,
            logical_target=dest_locator,
            attempts=1,
            error=make_storage_error(
                StorageErrorCode.PATH_UNAVAILABLE,
                "Source file does not exist or is a directory",
                category=ErrorCategory.PERSISTENCE,
                details={"logical_target": dest_locator},
            ),
        )

    try:
        with src_path.open("rb") as src_stream:
            return atomic_write_stream(
                workspace,
                dest_path,
                src_stream,
                area=destination_area,
                create_parents=create_parents,
                chunk_size=valid_chunk,
                expected_sha256=expected_sha256,
                verify_after_write=verify_after_write,
                restricted_permissions=restricted_permissions,
                retry_policy=retry_policy,
                sleep_fn=sleep_fn,
                operation="atomic_copy_file",
            )
    except OSError as exc:
        return StorageOutcome(
            operation="atomic_copy_file",
            status=StorageOperationStatus.FAILED,
            logical_target=dest_locator,
            attempts=1,
            error=classify_os_error(
                exc,
                operation="atomic_copy_file",
                logical_target=dest_locator,
            ),
        )


def _collect_temp_files(directory: Path, *, recursive: bool) -> list[Path]:
    found: list[Path] = []
    with os.scandir(directory) as entries:
        for entry in entries:
            entry_path = Path(entry.path)
            if _is_link_or_junction(entry_path):
                continue
            if entry.is_dir(follow_symlinks=False):
                if recursive:
                    found.extend(_collect_temp_files(entry_path, recursive=True))
                continue
            if entry.is_file(follow_symlinks=False) and is_incomplete_temp_file(entry.name):
                found.append(entry_path)
    return found


def cleanup_interrupted_temp_files(
    workspace: ManagedWorkspace,
    directory: Path | str,
    *,
    area: WorkspaceArea | None = None,
    recursive: bool = False,
    retry_policy: RetryPolicy | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> StorageOutcome:
    """Remove only orphaned ST1 staging temp files inside a managed directory."""
    target_dir = validate_managed_path(
        workspace,
        directory,
        area=area,
        must_exist=False,
        allow_symlinks=False,
        reject_boundary_root=False,
    )
    logical_target = (
        None if target_dir == workspace.root else to_logical_locator(workspace, target_dir)
    )

    if not target_dir.exists():
        return StorageOutcome(
            operation="cleanup_interrupted_temp_files",
            status=StorageOperationStatus.NO_OP,
            logical_target=logical_target,
            attempts=0,
            details={"scanned_count": 0, "removed_count": 0, "failed_count": 0},
        )
    if not target_dir.is_dir():
        return StorageOutcome(
            operation="cleanup_interrupted_temp_files",
            status=StorageOperationStatus.FAILED,
            logical_target=logical_target,
            attempts=1,
            error=make_storage_error(
                StorageErrorCode.PATH_UNAVAILABLE,
                "Target path for temp-file cleanup is not a directory",
                category=ErrorCategory.PERSISTENCE,
                details={**({"logical_target": logical_target} if logical_target else {})},
            ),
        )

    try:
        candidates = _collect_temp_files(target_dir, recursive=recursive)
    except OSError as exc:
        return StorageOutcome(
            operation="cleanup_interrupted_temp_files",
            status=StorageOperationStatus.FAILED,
            logical_target=logical_target,
            attempts=1,
            error=classify_os_error(
                exc,
                operation="cleanup_interrupted_temp_files",
                logical_target=logical_target,
            ),
        )

    removed_count = 0
    failed_count = 0
    total_attempts = 0
    first_error = None
    for temp_file in candidates:
        _, attempts, err = run_with_bounded_retry(
            lambda p=temp_file: p.unlink(missing_ok=True),
            operation="cleanup_interrupted_temp_files",
            policy=retry_policy,
            logical_target=to_logical_locator(workspace, temp_file),
            sleep_fn=sleep_fn,
        )
        total_attempts += attempts
        if err is not None:
            failed_count += 1
            if first_error is None:
                first_error = err
        else:
            removed_count += 1

    details = {
        "scanned_count": len(candidates),
        "removed_count": removed_count,
        "failed_count": failed_count,
    }
    if failed_count > 0:
        return StorageOutcome(
            operation="cleanup_interrupted_temp_files",
            status=StorageOperationStatus.FAILED,
            logical_target=logical_target,
            attempts=total_attempts,
            details=details,
            error=first_error,
        )
    if removed_count == 0:
        return StorageOutcome(
            operation="cleanup_interrupted_temp_files",
            status=StorageOperationStatus.NO_OP,
            logical_target=logical_target,
            attempts=total_attempts,
            details=details,
        )
    return StorageOutcome(
        operation="cleanup_interrupted_temp_files",
        status=StorageOperationStatus.SUCCEEDED,
        logical_target=logical_target,
        attempts=total_attempts,
        details=details,
    )
