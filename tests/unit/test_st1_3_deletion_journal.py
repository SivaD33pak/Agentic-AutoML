"""Tests for ST1.3 — Durable JSON State Recovery & Deletion Journal (XIV-168)."""

from __future__ import annotations

import pytest

from agentic_automl.config import ManagedWorkspace, WorkspaceArea
from agentic_automl.data import (
    DataError,
    DataErrorCode,
    DatasetLifecycleState,
    DatasetManager,
    DeletionAckResult,
    DeletionScope,
    DuplicateResolutionAction,
    DuplicateResolutionChoice,
    ExternalAckStatus,
)
from agentic_automl.storage import StorageErrorCode, atomic_write_text, load_json_state


class _ScopeMismatchD4:
    def delete_mappings(self, dataset_id: str, version_ids: tuple[str, ...]) -> DeletionAckResult:
        return DeletionAckResult(
            domain="D4",
            status=ExternalAckStatus.CONFIRMED,
            affected_version_ids=("v_wrong",),
        )


class _PendingD4:
    def delete_mappings(self, dataset_id: str, version_ids: tuple[str, ...]) -> DeletionAckResult:
        return DeletionAckResult(
            domain="D4",
            status=ExternalAckStatus.PENDING,
            affected_version_ids=version_ids,
            reason="transient lock",
        )


class _ConfirmedD4:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def delete_mappings(self, dataset_id: str, version_ids: tuple[str, ...]) -> DeletionAckResult:
        self.calls.append((dataset_id, version_ids))
        return DeletionAckResult(
            domain="D4",
            status=ExternalAckStatus.CONFIRMED,
            affected_version_ids=version_ids,
        )


class _ConfirmedE1:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def mark_versions_unavailable(
        self, dataset_id: str, version_ids: tuple[str, ...]
    ) -> DeletionAckResult:
        self.calls.append((dataset_id, version_ids))
        return DeletionAckResult(
            domain="E1",
            status=ExternalAckStatus.CONFIRMED,
            affected_version_ids=version_ids,
        )


@pytest.mark.unit
def test_load_json_state_cleans_interrupted_temp_files_and_rejects_corruption(
    isolated_workspace: ManagedWorkspace,
) -> None:
    ds_dir = isolated_workspace.ensure_area(WorkspaceArea.DATASETS)
    orphan = ds_dir / ".st1_tmp_interrupted.tmp"
    orphan.write_text("{partial", encoding="utf-8")

    atomic_write_text(
        isolated_workspace,
        "state.json",
        '{"ok": true}',
        area=WorkspaceArea.DATASETS,
    )
    res = load_json_state(isolated_workspace, "state.json", area=WorkspaceArea.DATASETS)
    assert res.ok is True
    assert res.exists is True
    assert res.data == {"ok": True}
    assert res.recovered_temp_files == 1
    assert not orphan.exists()

    # Corrupt persisted JSON must surface CORRUPTION_DETECTED, never empty dict
    (ds_dir / "corrupt.json").write_text("{not valid json", encoding="utf-8")
    corrupt_res = load_json_state(isolated_workspace, "corrupt.json", area=WorkspaceArea.DATASETS)
    assert corrupt_res.ok is False
    assert corrupt_res.error is not None
    assert corrupt_res.error.code == StorageErrorCode.CORRUPTION_DETECTED.value


@pytest.mark.unit
def test_journal_retry_exhaustion_scope_validation_and_resume_pending(
    isolated_workspace: ManagedWorkspace,
) -> None:
    manager = DatasetManager(isolated_workspace)
    v1 = manager.ingest_bytes(b"a,y\n1,0\n2,1\n", filename="v1.csv", dataset_name="journal_ds")
    assert v1.dataset_record is not None
    ds_id = v1.dataset_record.dataset_id
    manager.ingest_bytes(
        b"a,y\n1,0\n2,1\n3,0\n",
        filename="v2.csv",
        dataset_name="journal_ds",
        duplicate_choice=DuplicateResolutionChoice(
            action=DuplicateResolutionAction.NEW_VERSION,
            target_dataset_id=ds_id,
        ),
    )

    journal = manager.request_deletion(ds_id, scope=DeletionScope.VERSION, version_id="v1")
    # Repeated request for same scope is idempotent
    same = manager.request_deletion(ds_id, scope=DeletionScope.VERSION, version_id="v1")
    assert same.deletion_id == journal.deletion_id

    # Scope mismatch from D4 is caught and marked FAILED (never DELETED)
    mismatch = manager.advance_deletion(
        journal.deletion_id,
        d4_handler=_ScopeMismatchD4(),
        e1_handler=_ConfirmedE1(),
    )
    assert mismatch.is_complete is False
    assert mismatch.d4_mapping_ack.status == ExternalAckStatus.FAILED
    assert mismatch.e1_history_ack.status == ExternalAckStatus.CONFIRMED

    # Exhaust retry budget with repeated pending/failed steps
    pending_d4 = _PendingD4()
    e1_ok = _ConfirmedE1()
    for _ in range(journal.max_retries - 1):
        res = manager.advance_deletion(journal.deletion_id, d4_handler=pending_d4, e1_handler=e1_ok)
    assert res.retry_exhausted is True
    assert res.is_complete is False

    # Further ordinary advance stops cleanly and surfaces retry_exhausted
    stopped = manager.advance_deletion(journal.deletion_id, d4_handler=pending_d4, e1_handler=e1_ok)
    assert stopped.retry_exhausted is True
    assert stopped.last_error is not None
    assert stopped.last_error.retryable is False

    # Operator/recovery force_retry completes once D4 confirms
    d4_ok = _ConfirmedD4()
    finished = manager.advance_deletion(
        journal.deletion_id, d4_handler=d4_ok, e1_handler=e1_ok, force_retry=True
    )
    assert finished.is_complete is True
    assert finished.lifecycle_state == DatasetLifecycleState.DELETED
    assert finished.retry_exhausted is False

    # Dataset-level deletion via resume_pending_deletions after simulated restart
    j2 = manager.request_deletion(ds_id, scope=DeletionScope.DATASET)
    assert set(j2.affected_version_ids) == {"v1", "v2"}
    restarted = DatasetManager(isolated_workspace)
    resumed = restarted.resume_pending_deletions(d4_handler=d4_ok, e1_handler=e1_ok)
    assert any(item.deletion_id == j2.deletion_id and item.is_complete for item in resumed)

    # Corrupt deletion journal raises structured DataError
    (isolated_workspace.area_path(WorkspaceArea.DATASETS) / "deletion_journal.json").write_text(
        "{corrupt", encoding="utf-8"
    )
    with pytest.raises(DataError) as exc:
        restarted.list_deletion_journals()
    assert exc.value.error_info.code == DataErrorCode.INTEGRITY_FAILED.value
