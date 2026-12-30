"""Streaming SHA-256 hashing and constant-time integrity verification (ST1.1)."""

from __future__ import annotations

import hashlib
import hmac
from pathlib import Path
from typing import BinaryIO

from pydantic import ValidationError

from agentic_automl.config import ManagedWorkspace, WorkspaceArea
from agentic_automl.contracts import ChecksumAlgorithm, ChecksumInfo, ErrorCategory
from agentic_automl.storage.outcomes import (
    StorageError,
    StorageErrorCode,
    StorageOperationStatus,
    StorageOutcome,
    classify_os_error,
    make_storage_error,
)
from agentic_automl.storage.paths import to_logical_locator, validate_managed_path

DEFAULT_HASH_CHUNK_SIZE = 64 * 1024
MAX_HASH_CHUNK_SIZE = 64 * 1024 * 1024


def validate_chunk_size(chunk_size: int) -> int:
    """Validate streaming buffer chunk_size bounds."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise StorageError(
            make_storage_error(
                StorageErrorCode.INVALID_ARGUMENT,
                "chunk_size must be an integer",
                category=ErrorCategory.VALIDATION,
            )
        )
    if chunk_size < 1 or chunk_size > MAX_HASH_CHUNK_SIZE:
        raise StorageError(
            make_storage_error(
                StorageErrorCode.INVALID_ARGUMENT,
                f"chunk_size must be between 1 and {MAX_HASH_CHUNK_SIZE} bytes",
                category=ErrorCategory.VALIDATION,
            )
        )
    return chunk_size


def normalize_checksum(expected: ChecksumInfo | str) -> ChecksumInfo:
    """Validate and normalize an expected SHA-256 ChecksumInfo or hex digest string."""
    if isinstance(expected, ChecksumInfo):
        if expected.algorithm != ChecksumAlgorithm.SHA256:
            raise StorageError(
                make_storage_error(
                    StorageErrorCode.UNSUPPORTED_OPERATION,
                    f"Unsupported checksum algorithm '{expected.algorithm}'",
                    category=ErrorCategory.VALIDATION,
                )
            )
        return expected
    if not isinstance(expected, str):
        raise StorageError(
            make_storage_error(
                StorageErrorCode.INVALID_ARGUMENT,
                "Expected checksum must be a ChecksumInfo or SHA-256 hex string",
                category=ErrorCategory.VALIDATION,
            )
        )
    try:
        return ChecksumInfo(algorithm=ChecksumAlgorithm.SHA256, digest=expected)
    except ValidationError as exc:
        raise StorageError(
            make_storage_error(
                StorageErrorCode.INVALID_ARGUMENT,
                "Expected checksum must be a valid 64-character SHA-256 hex digest",
                category=ErrorCategory.VALIDATION,
            )
        ) from exc


def sha256_bytes(data: bytes | bytearray | memoryview) -> ChecksumInfo:
    """Compute a deterministic SHA-256 ChecksumInfo for an in-memory buffer."""
    digest = hashlib.sha256(data).hexdigest()
    return ChecksumInfo(algorithm=ChecksumAlgorithm.SHA256, digest=digest)


def sha256_stream(
    stream: BinaryIO,
    *,
    chunk_size: int = DEFAULT_HASH_CHUNK_SIZE,
) -> tuple[ChecksumInfo, int]:
    """Compute a deterministic SHA-256 ChecksumInfo and byte count from a binary stream."""
    valid_chunk = validate_chunk_size(chunk_size)
    hasher = hashlib.sha256()
    total_bytes = 0
    while True:
        chunk = stream.read(valid_chunk)
        if not chunk:
            break
        hasher.update(chunk)
        total_bytes += len(chunk)
    return ChecksumInfo(algorithm=ChecksumAlgorithm.SHA256, digest=hasher.hexdigest()), total_bytes


def compute_file_sha256(
    workspace: ManagedWorkspace,
    target: Path | str,
    *,
    area: WorkspaceArea | None = None,
    chunk_size: int = DEFAULT_HASH_CHUNK_SIZE,
) -> StorageOutcome:
    """Compute the SHA-256 digest of a managed workspace file using streaming reads."""
    valid_chunk = validate_chunk_size(chunk_size)
    resolved = validate_managed_path(
        workspace,
        target,
        area=area,
        must_exist=False,
        allow_symlinks=False,
        reject_boundary_root=True,
    )
    logical_target = to_logical_locator(workspace, resolved)

    if not resolved.exists() or resolved.is_dir():
        return StorageOutcome(
            operation="compute_file_sha256",
            status=StorageOperationStatus.FAILED,
            logical_target=logical_target,
            attempts=1,
            error=make_storage_error(
                StorageErrorCode.PATH_UNAVAILABLE,
                "Target file does not exist or is a directory",
                category=ErrorCategory.PERSISTENCE,
                details={"logical_target": logical_target},
            ),
        )

    try:
        with resolved.open("rb") as handle:
            checksum, total_bytes = sha256_stream(handle, chunk_size=valid_chunk)
    except OSError as exc:
        return StorageOutcome(
            operation="compute_file_sha256",
            status=StorageOperationStatus.FAILED,
            logical_target=logical_target,
            attempts=1,
            error=classify_os_error(
                exc,
                operation="compute_file_sha256",
                logical_target=logical_target,
            ),
        )

    return StorageOutcome(
        operation="compute_file_sha256",
        status=StorageOperationStatus.SUCCEEDED,
        logical_target=logical_target,
        attempts=1,
        bytes_processed=total_bytes,
        checksum=checksum,
    )


def verify_file_integrity(
    workspace: ManagedWorkspace,
    target: Path | str,
    expected_checksum: ChecksumInfo | str,
    *,
    expected_size_bytes: int | None = None,
    area: WorkspaceArea | None = None,
    chunk_size: int = DEFAULT_HASH_CHUNK_SIZE,
) -> StorageOutcome:
    """Verify a managed file against an expected SHA-256 checksum and optional byte size."""
    expected = normalize_checksum(expected_checksum)
    if expected_size_bytes is not None and (
        isinstance(expected_size_bytes, bool)
        or not isinstance(expected_size_bytes, int)
        or expected_size_bytes < 0
    ):
        raise StorageError(
            make_storage_error(
                StorageErrorCode.INVALID_ARGUMENT,
                "expected_size_bytes must be a non-negative integer",
                category=ErrorCategory.VALIDATION,
            )
        )

    hash_outcome = compute_file_sha256(
        workspace,
        target,
        area=area,
        chunk_size=chunk_size,
    )
    if not hash_outcome.ok or hash_outcome.checksum is None:
        return StorageOutcome(
            operation="verify_file_integrity",
            status=StorageOperationStatus.FAILED,
            logical_target=hash_outcome.logical_target,
            attempts=hash_outcome.attempts,
            error=hash_outcome.error,
        )

    actual = hash_outcome.checksum
    digest_match = hmac.compare_digest(actual.digest, expected.digest)
    size_match = (
        True
        if expected_size_bytes is None
        else hash_outcome.bytes_processed == expected_size_bytes
    )

    if not digest_match or not size_match:
        return StorageOutcome(
            operation="verify_file_integrity",
            status=StorageOperationStatus.FAILED,
            logical_target=hash_outcome.logical_target,
            attempts=1,
            bytes_processed=hash_outcome.bytes_processed,
            checksum=actual,
            error=make_storage_error(
                StorageErrorCode.INTEGRITY_MISMATCH,
                "File content integrity verification failed against expected checksum or size",
                category=ErrorCategory.PERSISTENCE,
                details={
                    "logical_target": hash_outcome.logical_target,
                    "digest_match": digest_match,
                    "size_match": size_match,
                    "expected_digest_prefix": expected.digest[:12],
                    "actual_digest_prefix": actual.digest[:12],
                },
            ),
        )

    return StorageOutcome(
        operation="verify_file_integrity",
        status=StorageOperationStatus.SUCCEEDED,
        logical_target=hash_outcome.logical_target,
        attempts=1,
        bytes_processed=hash_outcome.bytes_processed,
        checksum=actual,
        details={"verified": True},
    )
