"""Tests for ST1.1 — Streaming SHA-256 hashing, atomic writes, and safe cleanup."""

from __future__ import annotations

import errno
import hashlib
import io
import os
from pathlib import Path

import pytest

from agentic_automl.config import ManagedWorkspace, WorkspaceArea
from agentic_automl.contracts import ChecksumAlgorithm, ChecksumInfo
from agentic_automl.storage import (
    TEMP_FILE_PREFIX,
    TEMP_FILE_SUFFIX,
    RetryPolicy,
    StorageError,
    StorageErrorCode,
    StorageOperationStatus,
    atomic_copy_file,
    atomic_write_bytes,
    atomic_write_stream,
    atomic_write_text,
    cleanup_interrupted_temp_files,
    compute_file_sha256,
    is_incomplete_temp_file,
    safe_delete_directory,
    safe_delete_file,
    sha256_bytes,
    sha256_stream,
    verify_file_integrity,
)


class _InterruptingStream:
    """Binary stream that emits an initial chunk then raises an OSError mid-write."""

    def __init__(self, first_chunk: bytes, exc: OSError) -> None:
        self._chunk = first_chunk
        self._exc = exc
        self._sent = False

    def read(self, _size: int = -1) -> bytes:
        if not self._sent:
            self._sent = True
            return self._chunk
        raise self._exc


@pytest.mark.unit
def test_streaming_sha256_and_integrity_verification(
    isolated_workspace: ManagedWorkspace,
) -> None:
    payload = b"agentic-automl-streaming-digest-payload-" * 50
    expected_hex = hashlib.sha256(payload).hexdigest()

    assert sha256_bytes(payload).digest == expected_hex
    stream_checksum, stream_len = sha256_stream(io.BytesIO(payload), chunk_size=17)
    assert stream_checksum.digest == expected_hex
    assert stream_len == len(payload)

    write_res = atomic_write_bytes(
        isolated_workspace,
        "v1/data.bin",
        payload,
        area=WorkspaceArea.DATASETS,
        chunk_size=19,
    )
    assert write_res.ok
    assert write_res.checksum is not None
    assert write_res.checksum.digest == expected_hex
    assert write_res.bytes_processed == len(payload)

    hash_res = compute_file_sha256(
        isolated_workspace,
        "v1/data.bin",
        area=WorkspaceArea.DATASETS,
        chunk_size=13,
    )
    assert hash_res.ok
    assert hash_res.checksum == ChecksumInfo(
        algorithm=ChecksumAlgorithm.SHA256, digest=expected_hex
    )
    assert hash_res.bytes_processed == len(payload)

    verify_ok = verify_file_integrity(
        isolated_workspace,
        "v1/data.bin",
        expected_hex.upper(),
        expected_size_bytes=len(payload),
        area=WorkspaceArea.DATASETS,
    )
    assert verify_ok.ok
    assert verify_ok.details["verified"] is True

    # Mutate one byte on disk and confirm mismatch detection.
    target_path = isolated_workspace.area_path(WorkspaceArea.DATASETS) / "v1" / "data.bin"
    mutated = bytearray(target_path.read_bytes())
    mutated[0] ^= 0xFF
    target_path.write_bytes(bytes(mutated))

    verify_bad = verify_file_integrity(
        isolated_workspace,
        "v1/data.bin",
        expected_hex,
        expected_size_bytes=len(payload),
        area=WorkspaceArea.DATASETS,
    )
    assert not verify_bad.ok
    assert verify_bad.error is not None
    assert verify_bad.error.code == StorageErrorCode.INTEGRITY_MISMATCH.value
    assert verify_bad.error.details["digest_match"] is False
    assert verify_bad.error.details["size_match"] is True

    # Invalid chunk_size or malformed expected digest raises ST1.INVALID_ARGUMENT.
    with pytest.raises(StorageError) as bad_chunk:
        compute_file_sha256(
            isolated_workspace, "v1/data.bin", area=WorkspaceArea.DATASETS, chunk_size=0
        )
    assert bad_chunk.value.error_info.code == StorageErrorCode.INVALID_ARGUMENT.value

    with pytest.raises(StorageError) as bad_digest:
        verify_file_integrity(
            isolated_workspace, "v1/data.bin", "not-a-hex-digest", area=WorkspaceArea.DATASETS
        )
    assert bad_digest.value.error_info.code == StorageErrorCode.INVALID_ARGUMENT.value

    missing = compute_file_sha256(
        isolated_workspace, "v1/missing.bin", area=WorkspaceArea.DATASETS
    )
    assert not missing.ok
    assert missing.error is not None
    assert missing.error.code == StorageErrorCode.PATH_UNAVAILABLE.value


@pytest.mark.unit
def test_atomic_write_text_overwrite_and_durability_metadata(
    isolated_workspace: ManagedWorkspace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = atomic_write_text(
        isolated_workspace,
        "profiles/summary.json",
        '{"rows": 20}\n',
        area=WorkspaceArea.DATASETS,
        restricted_permissions=True,
    )
    assert first.ok
    assert first.durability is not None
    assert first.durability.atomic_replace_used is True
    assert first.durability.file_fsync_performed is True

    second = atomic_write_text(
        isolated_workspace,
        "profiles/summary.json",
        '{"rows": 40}\n',
        area=WorkspaceArea.DATASETS,
    )
    assert second.ok
    dest = isolated_workspace.area_path(WorkspaceArea.DATASETS) / "profiles" / "summary.json"
    assert dest.read_text(encoding="utf-8") == '{"rows": 40}\n'
    assert not any(is_incomplete_temp_file(p) for p in dest.parent.iterdir())

    # Exercise POSIX directory-fsync success and fallback code paths via monkeypatch.
    monkeypatch.setattr("agentic_automl.storage.atomic.os.name", "posix")
    monkeypatch.setattr("agentic_automl.storage.atomic.os.open", lambda *a, **kw: 99)
    monkeypatch.setattr("agentic_automl.storage.atomic.os.fsync", lambda _fd: None)
    monkeypatch.setattr("agentic_automl.storage.atomic.os.close", lambda _fd: None)
    from agentic_automl.storage.atomic import _fsync_directory

    dir_ok, note_ok = _fsync_directory(dest.parent, file_fsync_performed=True)
    assert dir_ok is True
    assert "not a multi-file transaction" in note_ok

    monkeypatch.setattr(
        "agentic_automl.storage.atomic.os.fsync",
        lambda _fd: (_ for _ in ()).throw(OSError(errno.EINVAL, "unsupported")),
    )
    dir_fb, note_fb = _fsync_directory(dest.parent, file_fsync_performed=True)
    assert dir_fb is False
    assert "unavailable" in note_fb


@pytest.mark.unit
def test_interrupted_write_corruption_and_replace_failure_leave_committed_file_intact(
    isolated_workspace: ManagedWorkspace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initial = b"committed-version-1"
    seed_res = atomic_write_bytes(
        isolated_workspace,
        "v1/dataset.csv",
        initial,
        area=WorkspaceArea.DATASETS,
    )
    assert seed_res.ok
    dest = isolated_workspace.area_path(WorkspaceArea.DATASETS) / "v1" / "dataset.csv"

    # 1. Interrupted stream mid-write (ENOSPC): destination untouched, no temp left behind.
    failing_stream = _InterruptingStream(b"partial-", OSError(errno.ENOSPC, "disk full"))
    interrupted = atomic_write_stream(
        isolated_workspace,
        "v1/dataset.csv",
        failing_stream,  # type: ignore[arg-type]
        area=WorkspaceArea.DATASETS,
    )
    assert not interrupted.ok
    assert interrupted.error is not None
    assert interrupted.error.code == StorageErrorCode.DISK_FULL.value
    assert dest.read_bytes() == initial
    assert not any(is_incomplete_temp_file(p) for p in dest.parent.iterdir())

    # 2. Expected SHA-256 mismatch before replace: destination untouched, temp cleaned up.
    mismatch = atomic_write_bytes(
        isolated_workspace,
        "v1/dataset.csv",
        b"new-unverified-bytes",
        area=WorkspaceArea.DATASETS,
        expected_sha256="0" * 64,
    )
    assert not mismatch.ok
    assert mismatch.error is not None
    assert mismatch.error.code == StorageErrorCode.INTEGRITY_MISMATCH.value
    assert dest.read_bytes() == initial
    assert not any(is_incomplete_temp_file(p) for p in dest.parent.iterdir())

    # 3. Simulated read-back corruption on temp file before replace.
    monkeypatch.setattr(
        "agentic_automl.storage.atomic.sha256_stream",
        lambda _stream, chunk_size=0: (
            ChecksumInfo(algorithm=ChecksumAlgorithm.SHA256, digest="f" * 64),
            3,
        ),
    )
    corrupt = atomic_write_bytes(
        isolated_workspace,
        "v1/dataset.csv",
        b"would-be-corrupted",
        area=WorkspaceArea.DATASETS,
        verify_after_write=True,
    )
    assert not corrupt.ok
    assert corrupt.error is not None
    assert corrupt.error.code == StorageErrorCode.CORRUPTION_DETECTED.value
    assert dest.read_bytes() == initial
    assert not any(is_incomplete_temp_file(p) for p in dest.parent.iterdir())
    monkeypatch.undo()

    # 4. Transient os.replace lock recovers on retry; persistent lock exhausts cleanly.
    replace_calls = {"count": 0}
    real_replace = os.replace

    def flaky_replace(src: Path, dst: Path) -> None:
        replace_calls["count"] += 1
        if replace_calls["count"] == 1:
            err = PermissionError("antivirus lock")
            err.winerror = 32  # type: ignore[attr-defined]
            raise err
        real_replace(src, dst)

    monkeypatch.setattr("agentic_automl.storage.atomic.os.replace", flaky_replace)
    recovered = atomic_write_bytes(
        isolated_workspace,
        "v1/dataset.csv",
        b"committed-version-2",
        area=WorkspaceArea.DATASETS,
        retry_policy=RetryPolicy(max_attempts=2, initial_delay_seconds=0.0),
        sleep_fn=lambda _d: None,
    )
    assert recovered.ok
    assert recovered.attempts == 2
    assert dest.read_bytes() == b"committed-version-2"

    def always_locked(_src: Path, _dst: Path) -> None:
        err = PermissionError("locked")
        err.winerror = 32  # type: ignore[attr-defined]
        raise err

    monkeypatch.setattr("agentic_automl.storage.atomic.os.replace", always_locked)
    exhausted = atomic_write_bytes(
        isolated_workspace,
        "v1/dataset.csv",
        b"committed-version-3",
        area=WorkspaceArea.DATASETS,
        retry_policy=RetryPolicy(max_attempts=2, initial_delay_seconds=0.0),
        sleep_fn=lambda _d: None,
    )
    assert not exhausted.ok
    assert exhausted.attempts == 2
    assert exhausted.error is not None
    assert exhausted.error.code == StorageErrorCode.RETRY_EXHAUSTED.value
    assert dest.read_bytes() == b"committed-version-2"
    assert not any(is_incomplete_temp_file(p) for p in dest.parent.iterdir())


@pytest.mark.unit
def test_atomic_copy_file_and_temp_pattern_guards(
    isolated_workspace: ManagedWorkspace,
    synthetic_classification_csv: Path,
) -> None:
    # External source rejected unless allow_external_source=True.
    with pytest.raises(StorageError) as exc_ext:
        atomic_copy_file(
            isolated_workspace,
            synthetic_classification_csv,
            "v1/raw.csv",
            destination_area=WorkspaceArea.DATASETS,
            allow_external_source=False,
        )
    assert exc_ext.value.error_info.code == StorageErrorCode.PATH_ESCAPE.value

    expected = sha256_bytes(synthetic_classification_csv.read_bytes())
    copied = atomic_copy_file(
        isolated_workspace,
        synthetic_classification_csv,
        "v1/raw.csv",
        destination_area=WorkspaceArea.DATASETS,
        allow_external_source=True,
        chunk_size=64,
        expected_sha256=expected,
    )
    assert copied.ok
    assert copied.checksum == expected
    copied_path = isolated_workspace.area_path(WorkspaceArea.DATASETS) / "v1" / "raw.csv"
    assert copied_path.read_bytes() == synthetic_classification_csv.read_bytes()

    # Targeting reserved staging filename is rejected.
    with pytest.raises(StorageError) as exc_tmp:
        atomic_write_bytes(
            isolated_workspace,
            f"v1/{TEMP_FILE_PREFIX}evil{TEMP_FILE_SUFFIX}",
            b"bad",
            area=WorkspaceArea.DATASETS,
        )
    assert exc_tmp.value.error_info.code == StorageErrorCode.INVALID_ARGUMENT.value


@pytest.mark.unit
def test_cleanup_interrupted_temp_files_only_removes_staging_files(
    isolated_workspace: ManagedWorkspace,
) -> None:
    datasets = isolated_workspace.ensure_area(WorkspaceArea.DATASETS)
    v1 = datasets / "v1"
    v1.mkdir()
    good_file = v1 / "dataset.csv"
    good_file.write_text("col\n1\n", encoding="utf-8")
    orphan_root = datasets / f"{TEMP_FILE_PREFIX}orphan1{TEMP_FILE_SUFFIX}"
    orphan_nested = v1 / f"{TEMP_FILE_PREFIX}orphan2{TEMP_FILE_SUFFIX}"
    orphan_root.write_bytes(b"partial1")
    orphan_nested.write_bytes(b"partial2")

    cleaned = cleanup_interrupted_temp_files(
        isolated_workspace,
        datasets,
        recursive=True,
    )
    assert cleaned.ok
    assert cleaned.status == StorageOperationStatus.SUCCEEDED
    assert cleaned.details["removed_count"] == 2
    assert cleaned.details["failed_count"] == 0
    assert not orphan_root.exists()
    assert not orphan_nested.exists()
    assert good_file.read_text(encoding="utf-8") == "col\n1\n"

    # Idempotent second run reports NO_OP.
    second = cleanup_interrupted_temp_files(isolated_workspace, datasets, recursive=True)
    assert second.ok
    assert second.status == StorageOperationStatus.NO_OP


@pytest.mark.unit
def test_safe_delete_file_idempotency_and_sibling_preservation(
    isolated_workspace: ManagedWorkspace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    datasets = isolated_workspace.ensure_area(WorkspaceArea.DATASETS)
    target = datasets / "v1" / "old.csv"
    sibling = datasets / "v1" / "keep.csv"
    target.parent.mkdir(parents=True)
    target.write_text("old", encoding="utf-8")
    sibling.write_text("keep", encoding="utf-8")

    deleted = safe_delete_file(
        isolated_workspace, "v1/old.csv", area=WorkspaceArea.DATASETS
    )
    assert deleted.ok
    assert deleted.status == StorageOperationStatus.SUCCEEDED
    assert not target.exists()
    assert sibling.read_text(encoding="utf-8") == "keep"

    # Idempotent repeat with missing_ok=True -> NO_OP; missing_ok=False -> FAILED.
    noop = safe_delete_file(
        isolated_workspace, "v1/old.csv", area=WorkspaceArea.DATASETS, missing_ok=True
    )
    assert noop.ok
    assert noop.status == StorageOperationStatus.NO_OP

    strict_missing = safe_delete_file(
        isolated_workspace, "v1/old.csv", area=WorkspaceArea.DATASETS, missing_ok=False
    )
    assert not strict_missing.ok
    assert strict_missing.error is not None
    assert strict_missing.error.code == StorageErrorCode.PATH_UNAVAILABLE.value

    # Refuses directory deletion.
    dir_attempt = safe_delete_file(
        isolated_workspace, "v1", area=WorkspaceArea.DATASETS
    )
    assert not dir_attempt.ok
    assert dir_attempt.error is not None
    assert dir_attempt.error.code == StorageErrorCode.PATH_UNAVAILABLE.value

    # Retry exhaustion reports FAILED without claiming success.
    def always_locked(_self: Path) -> None:
        err = PermissionError("file in use")
        err.winerror = 32  # type: ignore[attr-defined]
        raise err

    monkeypatch.setattr(Path, "unlink", always_locked)
    locked_res = safe_delete_file(
        isolated_workspace,
        "v1/keep.csv",
        area=WorkspaceArea.DATASETS,
        retry_policy=RetryPolicy(max_attempts=2, initial_delay_seconds=0.0),
        sleep_fn=lambda _d: None,
    )
    assert not locked_res.ok
    assert locked_res.attempts == 2
    assert locked_res.error is not None
    assert locked_res.error.code == StorageErrorCode.RETRY_EXHAUSTED.value
    assert sibling.exists()


@pytest.mark.unit
def test_safe_delete_directory_protections_and_link_safety(
    isolated_workspace: ManagedWorkspace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    datasets = isolated_workspace.ensure_area(WorkspaceArea.DATASETS)
    v1 = datasets / "ds_01" / "v1"
    v2 = datasets / "ds_01" / "v2"
    (v1 / "nested").mkdir(parents=True)
    (v1 / "nested" / "data.csv").write_text("1", encoding="utf-8")
    v2.mkdir(parents=True)
    (v2 / "keep.csv").write_text("2", encoding="utf-8")

    # Rejects deleting top-level WorkspaceArea roots.
    area_res = safe_delete_directory(isolated_workspace, "datasets")
    assert not area_res.ok
    assert area_res.error is not None
    assert area_res.error.code == StorageErrorCode.PATH_ESCAPE.value

    # Rejects non-empty directory when require_empty=True.
    non_empty = safe_delete_directory(
        isolated_workspace,
        "ds_01/v1",
        area=WorkspaceArea.DATASETS,
        require_empty=True,
    )
    assert not non_empty.ok
    assert v1.exists()

    # Deletes v1 tree cleanly while leaving v2 untouched.
    removed = safe_delete_directory(
        isolated_workspace,
        "ds_01/v1",
        area=WorkspaceArea.DATASETS,
    )
    assert removed.ok
    assert removed.status == StorageOperationStatus.SUCCEEDED
    assert removed.details["removed_files"] == 1
    assert removed.details["removed_dirs"] == 2
    assert not v1.exists()
    assert (v2 / "keep.csv").read_text(encoding="utf-8") == "2"

    # Idempotent repeat returns NO_OP.
    repeat = safe_delete_directory(
        isolated_workspace,
        "ds_01/v1",
        area=WorkspaceArea.DATASETS,
        missing_ok=True,
    )
    assert repeat.ok
    assert repeat.status == StorageOperationStatus.NO_OP

    # Symlink/junction inside tree aborts without deleting outside target.
    outside = tmp_path / "outside_important"
    outside.mkdir()
    outside_file = outside / "do_not_delete.txt"
    outside_file.write_text("safe", encoding="utf-8")
    trap_dir = datasets / "ds_02"
    trap_child = trap_dir / "link_child"
    trap_child.mkdir(parents=True)

    monkeypatch.setattr(
        "agentic_automl.storage.cleanup._is_link_or_junction",
        lambda p: p.name == "link_child",
    )
    aborted = safe_delete_directory(
        isolated_workspace,
        "ds_02",
        area=WorkspaceArea.DATASETS,
    )
    assert not aborted.ok
    assert aborted.error is not None
    assert aborted.error.code == StorageErrorCode.PATH_ESCAPE.value
    assert outside_file.exists()
