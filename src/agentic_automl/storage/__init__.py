"""Shared local filesystem and integrity primitives for Agentic AutoML (ST1.1).

Ownership & Boundaries:
- ST1 supplies reusable low-level filesystem, safe path confinement, streaming SHA-256
  hashing, single-file atomic write/replace, bounded retry, and cleanup primitives.
- Domain owners retain all business policy and lifecycle decisions: D1 (datasets, leases,
  deletion orchestration), D4 (protected privacy mappings), E1 (SQLite experiment history),
  A1 (run/process evidence), P4 (execution sandbox), and S3 (artifact manifests/export).
- ST1 consumes F1 workspace conventions and F3 contracts without modifying either domain.

Platform & Security Limitations (Windows & Linux):
- Single-file ``os.replace`` atomicity is NOT a transaction across multiple files, SQLite,
  or domain boundaries.
- On POSIX, ST1 attempts file ``os.fsync`` and parent-directory ``fsync`` where supported by
  the underlying filesystem. On Windows, Python does not support directory ``fsync``, and
  transient file locks (e.g., AV scanners or open handles) can reject replace until bounded
  retries succeed or exhaust.
- Restrictive permissions (``0o700``/``0o600`` on POSIX; user-account NTFS ACLs on Windows)
  are NOT encryption and do not protect against privileged host users or compromised hosts.
- SHA-256 hashes verify content integrity and comparison only; they are not encryption or
  access control. ST1 path helpers are NOT a security sandbox (P4 owns sandboxing).
"""

from agentic_automl.storage.atomic import (
    TEMP_FILE_PREFIX,
    TEMP_FILE_SUFFIX,
    atomic_copy_file,
    atomic_write_bytes,
    atomic_write_stream,
    atomic_write_text,
    cleanup_interrupted_temp_files,
    is_incomplete_temp_file,
)
from agentic_automl.storage.cleanup import (
    safe_delete_directory,
    safe_delete_file,
)
from agentic_automl.storage.hashing import (
    DEFAULT_HASH_CHUNK_SIZE,
    MAX_HASH_CHUNK_SIZE,
    compute_file_sha256,
    normalize_checksum,
    sha256_bytes,
    sha256_stream,
    verify_file_integrity,
)
from agentic_automl.storage.outcomes import (
    PlatformDurabilityInfo,
    RetryPolicy,
    StorageError,
    StorageErrorCode,
    StorageOperationStatus,
    StorageOutcome,
    classify_os_error,
    is_transient_os_error,
    make_storage_error,
    run_with_bounded_retry,
)
from agentic_automl.storage.paths import (
    apply_owner_only_permissions,
    ensure_directory,
    resolve_safe_path,
    to_logical_locator,
    validate_managed_path,
)
from agentic_automl.storage.recovery import (
    JournalStepRecord,
    JournalStepStatus,
    JsonStateLoadResult,
    check_process_alive,
    load_json_state,
    save_json_state,
)

__all__ = [
    "DEFAULT_HASH_CHUNK_SIZE",
    "MAX_HASH_CHUNK_SIZE",
    "TEMP_FILE_PREFIX",
    "TEMP_FILE_SUFFIX",
    "JournalStepRecord",
    "JournalStepStatus",
    "JsonStateLoadResult",
    "PlatformDurabilityInfo",
    "RetryPolicy",
    "StorageError",
    "StorageErrorCode",
    "StorageOperationStatus",
    "StorageOutcome",
    "apply_owner_only_permissions",
    "atomic_copy_file",
    "atomic_write_bytes",
    "atomic_write_stream",
    "atomic_write_text",
    "check_process_alive",
    "classify_os_error",
    "cleanup_interrupted_temp_files",
    "compute_file_sha256",
    "ensure_directory",
    "is_incomplete_temp_file",
    "is_transient_os_error",
    "load_json_state",
    "make_storage_error",
    "normalize_checksum",
    "resolve_safe_path",
    "run_with_bounded_retry",
    "safe_delete_directory",
    "safe_delete_file",
    "save_json_state",
    "sha256_bytes",
    "sha256_stream",
    "to_logical_locator",
    "validate_managed_path",
    "verify_file_integrity",
]
