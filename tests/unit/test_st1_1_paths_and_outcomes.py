"""Tests for ST1.1 — Safe path confinement, error classification, retries, and F3 outcomes."""

from __future__ import annotations

import ast
import errno
import io
import json
import os
from pathlib import Path

import pytest

from agentic_automl.config import (
    ManagedWorkspace,
    WorkspaceArea,
    configure_logging,
    create_test_settings,
)
from agentic_automl.contracts import (
    ErrorCategory,
    deserialize_contract_json,
    serialize_contract_json,
)
from agentic_automl.storage import (
    RetryPolicy,
    StorageError,
    StorageErrorCode,
    StorageOperationStatus,
    StorageOutcome,
    apply_owner_only_permissions,
    classify_os_error,
    ensure_directory,
    is_transient_os_error,
    resolve_safe_path,
    run_with_bounded_retry,
    to_logical_locator,
    validate_managed_path,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
STORAGE_DIR = REPO_ROOT / "src" / "agentic_automl" / "storage"


@pytest.mark.unit
def test_resolve_safe_path_and_logical_locator(isolated_workspace: ManagedWorkspace) -> None:
    path = resolve_safe_path(
        isolated_workspace,
        "v1",
        "dataset.csv",
        area=WorkspaceArea.DATASETS,
    )
    expected = (isolated_workspace.area_path(WorkspaceArea.DATASETS) / "v1" / "dataset.csv")
    assert path == expected.resolve(strict=False)
    assert to_logical_locator(isolated_workspace, path) == "datasets/v1/dataset.csv"

    # Relative and already-in-workspace paths both pass validate_managed_path.
    assert validate_managed_path(
        isolated_workspace,
        "v1/dataset.csv",
        area=WorkspaceArea.DATASETS,
        reject_boundary_root=True,
    ) == path
    assert validate_managed_path(
        isolated_workspace,
        path,
        area=WorkspaceArea.DATASETS,
        reject_boundary_root=True,
    ) == path


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_target",
    [
        "../outside.txt",
        "sub/../../escape.txt",
        "/etc/passwd",
        "C:\\Windows\\System32\\drivers\\etc\\hosts",
        "\\\\server\\share\\file.csv",
        "bad\x00name.csv",
    ],
)
def test_path_traversal_and_external_paths_are_rejected(
    isolated_workspace: ManagedWorkspace,
    bad_target: str,
) -> None:
    with pytest.raises(StorageError) as exc_info:
        validate_managed_path(isolated_workspace, bad_target, area=WorkspaceArea.DATASETS)
    assert exc_info.value.error_info.code == StorageErrorCode.PATH_ESCAPE.value


@pytest.mark.unit
def test_rejects_boundary_root_and_outside_absolute_path(
    isolated_workspace: ManagedWorkspace,
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("x", encoding="utf-8")

    with pytest.raises(StorageError) as exc_outside:
        validate_managed_path(isolated_workspace, outside)
    assert exc_outside.value.error_info.code == StorageErrorCode.PATH_ESCAPE.value

    with pytest.raises(StorageError) as exc_root:
        validate_managed_path(
            isolated_workspace, isolated_workspace.root, reject_boundary_root=True
        )
    assert exc_root.value.error_info.code == StorageErrorCode.PATH_ESCAPE.value

    with pytest.raises(StorageError) as exc_missing:
        resolve_safe_path(isolated_workspace, "missing.txt", must_exist=True)
    assert exc_missing.value.error_info.code == StorageErrorCode.PATH_UNAVAILABLE.value

    with pytest.raises(StorageError) as exc_empty:
        validate_managed_path(isolated_workspace, "   ")
    assert exc_empty.value.error_info.code == StorageErrorCode.INVALID_ARGUMENT.value


@pytest.mark.unit
def test_symlink_and_junction_escape_rejected_deterministically(
    isolated_workspace: ManagedWorkspace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    datasets_dir = isolated_workspace.ensure_area(WorkspaceArea.DATASETS)
    link_dir = datasets_dir / "linked"
    link_dir.mkdir()
    outside_target = tmp_path / "outside_secret"
    outside_target.mkdir()

    monkeypatch.setattr(
        "agentic_automl.storage.paths._is_link_or_junction",
        lambda p: p.name == "linked",
    )
    monkeypatch.setattr("os.readlink", lambda p: str(outside_target))

    with pytest.raises(StorageError) as exc_disallowed:
        resolve_safe_path(
            isolated_workspace,
            "linked/file.csv",
            area=WorkspaceArea.DATASETS,
            allow_symlinks=False,
        )
    assert exc_disallowed.value.error_info.code == StorageErrorCode.PATH_ESCAPE.value

    with pytest.raises(StorageError) as exc_escape:
        resolve_safe_path(
            isolated_workspace,
            "linked/file.csv",
            area=WorkspaceArea.DATASETS,
            allow_symlinks=True,
        )
    assert exc_escape.value.error_info.code == StorageErrorCode.PATH_ESCAPE.value


@pytest.mark.unit
def test_real_os_symlink_escape_when_supported(
    isolated_workspace: ManagedWorkspace,
    tmp_path: Path,
) -> None:
    datasets_dir = isolated_workspace.ensure_area(WorkspaceArea.DATASETS)
    outside_dir = tmp_path / "external_dir"
    outside_dir.mkdir()
    (outside_dir / "secret.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    symlink_path = datasets_dir / "escape_link"
    try:
        os.symlink(outside_dir, symlink_path, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Host OS/privileges do not allow unprivileged symlinks: {exc}")

    with pytest.raises(StorageError) as exc_info:
        resolve_safe_path(
            isolated_workspace,
            "escape_link/secret.csv",
            area=WorkspaceArea.DATASETS,
        )
    assert exc_info.value.error_info.code == StorageErrorCode.PATH_ESCAPE.value


@pytest.mark.unit
def test_ensure_directory_and_permission_behavior(
    isolated_workspace: ManagedWorkspace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outcome = ensure_directory(
        isolated_workspace,
        "v1",
        "nested",
        area=WorkspaceArea.DATASETS,
        restricted_permissions=True,
    )
    assert outcome.ok
    assert outcome.status == StorageOperationStatus.SUCCEEDED
    assert outcome.logical_target == "datasets/v1/nested"
    assert "permissions_applied" in outcome.details
    assert "not encryption" in str(outcome.details["permissions_note"]).lower()

    # Repeating without restricted_permissions yields NO_OP.
    repeat = ensure_directory(
        isolated_workspace,
        "v1",
        "nested",
        area=WorkspaceArea.DATASETS,
        restricted_permissions=False,
    )
    assert repeat.ok
    assert repeat.status == StorageOperationStatus.NO_OP

    # File colliding with directory path returns PATH_UNAVAILABLE.
    file_target = isolated_workspace.ensure_area(WorkspaceArea.TEMP) / "regular_file"
    file_target.write_text("data", encoding="utf-8")
    collision = ensure_directory(isolated_workspace, "regular_file", area=WorkspaceArea.TEMP)
    assert not collision.ok
    assert collision.error is not None
    assert collision.error.code == StorageErrorCode.PATH_UNAVAILABLE.value

    # Verify POSIX chmod branch via monkeypatch.
    chmod_calls: list[tuple[str, int]] = []
    monkeypatch.setattr("agentic_automl.storage.paths.os.name", "posix")
    monkeypatch.setattr(
        "agentic_automl.storage.paths.os.chmod",
        lambda p, mode: chmod_calls.append((os.fspath(p), mode)),
    )
    applied_dir, _ = apply_owner_only_permissions(file_target, is_directory=True)
    applied_file, _ = apply_owner_only_permissions(file_target, is_directory=False)
    assert applied_dir is True and applied_file is True
    assert chmod_calls == [(os.fspath(file_target), 0o700), (os.fspath(file_target), 0o600)]


@pytest.mark.unit
def test_classify_os_error_covers_all_required_failure_categories() -> None:
    perm_err = classify_os_error(
        PermissionError(errno.EACCES, "denied"),
        operation="write",
        logical_target="datasets/a.csv",
    )
    assert perm_err.code == StorageErrorCode.PERMISSION_DENIED.value
    assert perm_err.category == ErrorCategory.PERSISTENCE

    missing_err = classify_os_error(
        FileNotFoundError(errno.ENOENT, "missing"),
        operation="read",
        logical_target="datasets/a.csv",
    )
    assert missing_err.code == StorageErrorCode.PATH_UNAVAILABLE.value

    disk_err = classify_os_error(
        OSError(errno.ENOSPC, "no space left on device"),
        operation="write",
    )
    assert disk_err.code == StorageErrorCode.DISK_FULL.value
    assert disk_err.category == ErrorCategory.RESOURCE
    assert disk_err.retryable is False

    win_disk = OSError("disk full")
    win_disk.winerror = 112  # type: ignore[attr-defined]
    assert classify_os_error(win_disk, operation="write").code == StorageErrorCode.DISK_FULL.value

    exdev_err = classify_os_error(OSError(errno.EXDEV, "cross-device"), operation="replace")
    assert exdev_err.code == StorageErrorCode.UNSUPPORTED_OPERATION.value
    assert exdev_err.category == ErrorCategory.EXECUTION

    io_err = classify_os_error(OSError(errno.EIO, "hardware I/O error"), operation="read")
    assert io_err.code == StorageErrorCode.IO_FAILURE.value
    assert io_err.retryable is False

    transient_win = PermissionError("sharing violation")
    transient_win.winerror = 32  # type: ignore[attr-defined]
    assert is_transient_os_error(transient_win) is True


@pytest.mark.unit
def test_bounded_retry_succeeds_then_exhausts_without_false_success() -> None:
    policy = RetryPolicy(
        max_attempts=3,
        initial_delay_seconds=0.05,
        backoff_multiplier=2.0,
        max_delay_seconds=0.08,
    )
    sleeps: list[float] = []
    attempts_seen = {"count": 0}

    def flaky() -> str:
        attempts_seen["count"] += 1
        if attempts_seen["count"] < 3:
            err = PermissionError("sharing violation")
            err.winerror = 32  # type: ignore[attr-defined]
            raise err
        return "ok"

    res, attempts, error = run_with_bounded_retry(
        flaky,
        operation="replace",
        policy=policy,
        logical_target="datasets/a.csv",
        sleep_fn=sleeps.append,
    )
    assert res == "ok"
    assert attempts == 3
    assert error is None
    assert sleeps == [0.05, 0.08]

    # Persistent transient failure exhausts and wraps originating error.
    exhausted_sleeps: list[float] = []

    def always_busy() -> str:
        raise OSError(errno.EBUSY, "busy")

    res2, attempts2, err2 = run_with_bounded_retry(
        always_busy,
        operation="replace",
        policy=policy,
        logical_target="datasets/a.csv",
        sleep_fn=exhausted_sleeps.append,
    )
    assert res2 is None
    assert attempts2 == 3
    assert len(exhausted_sleeps) == 2
    assert err2 is not None
    assert err2.code == StorageErrorCode.RETRY_EXHAUSTED.value
    assert err2.origin_code == StorageErrorCode.IO_FAILURE.value
    assert err2.origin_domain == "ST1"

    # Non-transient failure fails immediately on attempt 1.
    non_transient_sleeps: list[float] = []
    _, attempts3, err3 = run_with_bounded_retry(
        lambda: (_ for _ in ()).throw(OSError(errno.ENOSPC, "full")),
        operation="write",
        policy=policy,
        sleep_fn=non_transient_sleeps.append,
    )
    assert attempts3 == 1
    assert non_transient_sleeps == []
    assert err3 is not None
    assert err3.code == StorageErrorCode.DISK_FULL.value

    # NotImplementedError maps to UNSUPPORTED_OPERATION without retrying.
    _, attempts4, err4 = run_with_bounded_retry(
        lambda: (_ for _ in ()).throw(NotImplementedError("unsupported")),
        operation="fsync",
        policy=policy,
    )
    assert attempts4 == 1
    assert err4 is not None
    assert err4.code == StorageErrorCode.UNSUPPORTED_OPERATION.value


@pytest.mark.unit
def test_storage_outcome_json_round_trip_and_no_raw_host_paths_in_logs(
    isolated_workspace: ManagedWorkspace,
    tmp_path: Path,
) -> None:
    err = classify_os_error(
        PermissionError(errno.EACCES, f"cannot access {isolated_workspace.root}"),
        operation="atomic_write_bytes",
        logical_target="datasets/v1/train.csv",
    )
    outcome = StorageOutcome(
        operation="atomic_write_bytes",
        status=StorageOperationStatus.FAILED,
        logical_target="datasets/v1/train.csv",
        attempts=1,
        error=err,
    )
    serialized = serialize_contract_json(outcome)
    round_tripped = deserialize_contract_json(StorageOutcome, serialized)
    assert round_tripped == outcome

    # Verify raw host absolute path never enters ErrorInfo or structured logs.
    host_root = str(isolated_workspace.root)
    assert host_root not in serialized

    log_buf = io.StringIO()
    test_cfg = create_test_settings(tmp_path / "log_cfg", app_overrides={"log_format": "json"})
    logger = configure_logging(
        test_cfg.app,
        stream=log_buf,
        logger_name="agentic_automl.st1_test",
    )
    logger.error(
        "Storage operation failed: %s",
        json.dumps(json.loads(serialize_contract_json(err))),
    )
    assert host_root not in log_buf.getvalue()


@pytest.mark.unit
def test_storage_package_respects_dependency_and_ownership_boundaries() -> None:
    forbidden_roots = {
        "ollama",
        "sqlite3",
        "docker",
        "streamlit",
        "pandas",
        "numpy",
        "sklearn",
        "optuna",
        "shap",
        "httpx",
        "requests",
        "fastapi",
    }
    forbidden_siblings = (
        "agentic_automl.llm",
        "agentic_automl.data",
        "agentic_automl.privacy",
        "agentic_automl.pipelines",
        "agentic_automl.sandbox",
        "agentic_automl.training",
        "agentic_automl.memory",
        "agentic_automl.agents",
        "agentic_automl.ui",
    )

    py_files = sorted(STORAGE_DIR.glob("*.py"))
    assert len(py_files) >= 6

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    assert root not in forbidden_roots
                    assert not alias.name.startswith(forbidden_siblings)
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".", 1)[0]
                assert root not in forbidden_roots
                assert not node.module.startswith(forbidden_siblings)
