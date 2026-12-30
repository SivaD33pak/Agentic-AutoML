"""Tests for D1.5 — Retention, leases, crash reconciliation, and deletion journal (XIV-28)."""

from __future__ import annotations

import ast
from datetime import UTC, datetime, timedelta
from pathlib import Path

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
    LeaseStatus,
    RunLivenessState,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "src" / "agentic_automl" / "data"


class _FakeRunLiveness:
    def __init__(self, states: dict[str, RunLivenessState]) -> None:
        self.states = states

    def get_run_liveness(self, run_id: str) -> RunLivenessState:
        return self.states.get(run_id, RunLivenessState.MISSING)


class _FakeTerminator:
    def __init__(self, should_succeed: bool = True) -> None:
        self.should_succeed = should_succeed
        self.calls: list[tuple[str, str, str]] = []

    def terminate_run(self, run_id: str, *, dataset_id: str, version_id: str) -> bool:
        self.calls.append((run_id, dataset_id, version_id))
        return self.should_succeed


class _FakeD4Handler:
    def __init__(self, status: ExternalAckStatus = ExternalAckStatus.CONFIRMED) -> None:
        self.status = status
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def delete_mappings(self, dataset_id: str, version_ids: tuple[str, ...]) -> DeletionAckResult:
        self.calls.append((dataset_id, version_ids))
        return DeletionAckResult(
            domain="D4",
            status=self.status,
            affected_version_ids=version_ids,
            reason=None if self.status == ExternalAckStatus.CONFIRMED else "d4 pending/failed",
        )


class _FakeE1Handler:
    def __init__(
        self,
        status: ExternalAckStatus = ExternalAckStatus.CONFIRMED,
        *,
        raise_exc: bool = False,
    ) -> None:
        self.status = status
        self.raise_exc = raise_exc
        self.calls: list[tuple[str, tuple[str, ...]]] = []
        self.preserved_history_records = 3

    def mark_versions_unavailable(
        self, dataset_id: str, version_ids: tuple[str, ...]
    ) -> DeletionAckResult:
        self.calls.append((dataset_id, version_ids))
        if self.raise_exc:
            raise RuntimeError("sqlite busy")
        return DeletionAckResult(
            domain="E1",
            status=self.status,
            affected_version_ids=version_ids,
            reason=None if self.status == ExternalAckStatus.CONFIRMED else "e1 failed",
        )


@pytest.mark.unit
def test_access_leases_heartbeat_drain_and_crash_reconciliation(
    isolated_workspace: ManagedWorkspace,
) -> None:
    manager = DatasetManager(isolated_workspace)
    res = manager.ingest_bytes(b"a,b\n1,0\n2,1\n", filename="leases.csv", dataset_name="ds_lease")
    assert res.dataset_record is not None
    assert res.version_record is not None
    ds_id = res.dataset_record.dataset_id
    ver_id = res.version_record.version_id

    lease = manager.acquire_lease(ds_id, ver_id, run_id="run_lease_01", holder="P4")
    renewed = manager.renew_lease(lease.lease_id)
    assert renewed.last_heartbeat_at >= lease.last_heartbeat_at

    # Simulated old timestamp alone NEVER invalidates an active lease without A1 evidence.
    leases_path = isolated_workspace.area_path(WorkspaceArea.DATASETS) / "leases.json"
    old_ts = (datetime.now(UTC) - timedelta(hours=24)).isoformat()
    leases_raw = leases_path.read_text(encoding="utf-8")
    leases_path.write_text(
        leases_raw.replace(renewed.last_heartbeat_at.isoformat().replace("+00:00", "Z"), old_ts),
        encoding="utf-8",
    )

    restarted = DatasetManager(isolated_workspace)
    still_active = restarted.reconcile_leases(
        ds_id, liveness_provider=_FakeRunLiveness({"run_lease_01": RunLivenessState.AMBIGUOUS})
    )
    assert still_active[0].status == LeaseStatus.ACTIVE

    # Requesting deletion transitions to DELETION_PENDING and blocks new leases immediately.
    journal = restarted.request_deletion(ds_id, scope=DeletionScope.DATASET)
    assert journal.lifecycle_state == DatasetLifecycleState.DELETION_PENDING
    with pytest.raises(DataError) as exc_new_lease:
        restarted.acquire_lease(ds_id, ver_id, run_id="run_lease_02")
    assert exc_new_lease.value.error_info.code == DataErrorCode.LEASE_REJECTED.value

    # Active lease prevents DELETING until terminated/released.
    d4 = _FakeD4Handler()
    e1 = _FakeE1Handler()
    blocked = restarted.advance_deletion(
        journal.deletion_id,
        d4_handler=d4,
        e1_handler=e1,
        liveness_provider=_FakeRunLiveness({"run_lease_01": RunLivenessState.ACTIVE}),
    )
    assert blocked.lifecycle_state == DatasetLifecycleState.DELETION_PENDING
    assert blocked.last_error is not None
    assert blocked.last_error.code == DataErrorCode.DELETION_BLOCKED.value
    assert d4.calls == []

    # Verified termination releases lease and allows deletion to finish.
    terminator = _FakeTerminator(should_succeed=True)
    completed = restarted.advance_deletion(
        journal.deletion_id,
        d4_handler=d4,
        e1_handler=e1,
        liveness_provider=_FakeRunLiveness({"run_lease_01": RunLivenessState.ACTIVE}),
        terminator=terminator,
    )
    assert terminator.calls == [("run_lease_01", ds_id, ver_id)]
    assert completed.is_complete is True
    assert completed.lifecycle_state == DatasetLifecycleState.DELETED
    assert completed.warning is not None
    assert "historical experiment records are preserved" in completed.warning


@pytest.mark.unit
def test_partial_deletion_recovery_and_version_scope_exactness(
    isolated_workspace: ManagedWorkspace,
) -> None:
    manager = DatasetManager(isolated_workspace)
    v1 = manager.ingest_bytes(b"x,y\n1,0\n2,1\n", filename="v1.csv", dataset_name="multi")
    assert v1.dataset_record is not None
    ds_id = v1.dataset_record.dataset_id
    v2 = manager.ingest_bytes(
        b"x,y\n1,0\n2,1\n3,0\n",
        filename="v2.csv",
        dataset_name="multi",
        duplicate_choice=DuplicateResolutionChoice(
            action=DuplicateResolutionAction.NEW_VERSION,
            target_dataset_id=ds_id,
        ),
    )
    assert v2.version_record is not None

    # Delete ONLY v1; v2 must remain AVAILABLE.
    journal = manager.request_deletion(ds_id, scope=DeletionScope.VERSION, version_id="v1")
    assert journal.affected_version_ids == ("v1",)

    # Simulate D4 pending and E1 exception: DELETED must NOT be reported prematurely.
    d4_pending = _FakeD4Handler(status=ExternalAckStatus.PENDING)
    e1_fail = _FakeE1Handler(raise_exc=True)
    partial = manager.advance_deletion(
        journal.deletion_id, d4_handler=d4_pending, e1_handler=e1_fail
    )
    assert partial.lifecycle_state == DatasetLifecycleState.DELETING
    assert partial.is_complete is False
    assert partial.original_data_ack.status == ExternalAckStatus.CONFIRMED
    assert partial.d4_mapping_ack.status == ExternalAckStatus.PENDING
    assert partial.e1_history_ack.status == ExternalAckStatus.FAILED
    assert partial.retry_count == 1

    # Simulated restart resumes incomplete work idempotently and completes once D4 & E1 confirm.
    restarted = DatasetManager(isolated_workspace)
    d4_ok = _FakeD4Handler(status=ExternalAckStatus.CONFIRMED)
    e1_ok = _FakeE1Handler(status=ExternalAckStatus.CONFIRMED)
    finished = restarted.advance_deletion(journal.deletion_id, d4_handler=d4_ok, e1_handler=e1_ok)
    assert finished.is_complete is True
    assert finished.lifecycle_state == DatasetLifecycleState.DELETED
    assert d4_ok.calls == [(ds_id, ("v1",))]
    assert e1_ok.calls == [(ds_id, ("v1",))]
    assert e1_ok.preserved_history_records == 3

    # v1 is unavailable; v2 remains fully intact and selectable.
    with pytest.raises(DataError) as exc_v1:
        restarted.select_managed_dataset(ds_id, version_id="v1")
    assert exc_v1.value.error_info.code == DataErrorCode.DATASET_UNAVAILABLE.value
    v2_ok = restarted.select_managed_dataset(ds_id, version_id="v2")
    assert v2_ok.accepted is True


@pytest.mark.unit
def test_data_package_respects_domain_and_dependency_boundaries() -> None:
    forbidden_roots = {
        "ollama",
        "sqlite3",
        "docker",
        "streamlit",
        "sklearn",
        "optuna",
        "shap",
        "fastapi",
    }
    forbidden_siblings = (
        "agentic_automl.llm",
        "agentic_automl.privacy",
        "agentic_automl.pipelines",
        "agentic_automl.sandbox",
        "agentic_automl.training",
        "agentic_automl.memory",
        "agentic_automl.agents",
        "agentic_automl.ui",
    )

    py_files = sorted(DATA_DIR.glob("*.py"))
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
