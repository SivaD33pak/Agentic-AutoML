"""Tests for ST1.2 — Dataset Access Leases, Process Probes & Crash Recovery (XIV-167)."""

from __future__ import annotations

import os
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from agentic_automl.agents import RunState, WorkflowStateService
from agentic_automl.config import ManagedWorkspace, WorkspaceArea
from agentic_automl.data import (
    DataError,
    DataErrorCode,
    DatasetManager,
    DeletionAckResult,
    DeletionScope,
    ExternalAckStatus,
    LeaseStatus,
    RunLivenessState,
)
from agentic_automl.sandbox import P4ExecutionTerminator, RawContainerRun
from agentic_automl.storage import check_process_alive


class _StubSandboxAdapter:
    def __init__(self, *, cleanup_ok: bool = True, raise_exc: bool = False) -> None:
        self.cleanup_ok = cleanup_ok
        self.raise_exc = raise_exc
        self.cleaned: list[str] = []

    def check_image_available(self, image: str) -> tuple[bool, str | None]:
        return True, None

    def run_container(self, **kwargs) -> RawContainerRun:
        raise NotImplementedError

    def cleanup_container(self, container_name: str) -> tuple[bool, str | None]:
        self.cleaned.append(container_name)
        if self.raise_exc:
            raise RuntimeError("docker daemon unreachable")
        return self.cleanup_ok, (None if self.cleanup_ok else "container stuck")


class _ConfirmedD4:
    def delete_mappings(self, dataset_id: str, version_ids: tuple[str, ...]) -> DeletionAckResult:
        return DeletionAckResult(
            domain="D4", status=ExternalAckStatus.CONFIRMED, affected_version_ids=version_ids
        )


class _ConfirmedE1:
    def mark_versions_unavailable(
        self, dataset_id: str, version_ids: tuple[str, ...]
    ) -> DeletionAckResult:
        return DeletionAckResult(
            domain="E1", status=ExternalAckStatus.CONFIRMED, affected_version_ids=version_ids
        )


@pytest.mark.unit
def test_check_process_alive_handles_current_invalid_and_missing_pids() -> None:
    assert check_process_alive(os.getpid()) is True
    assert check_process_alive(0) is False
    assert check_process_alive(-5) is False
    # Extremely high PID not expected to exist; should return False or None (never True)
    res = check_process_alive(999_999_991)
    assert res in {False, None}


@pytest.mark.unit
def test_heartbeat_renewal_and_a1_restart_liveness_reconciliation(
    isolated_workspace: ManagedWorkspace,
) -> None:
    manager = DatasetManager(isolated_workspace)
    intake = manager.ingest_bytes(b"f1,y\n1,0\n2,1\n", filename="lease.csv", dataset_name="l_ds")
    assert intake.dataset_record is not None
    assert intake.version_record is not None
    ds_id = intake.dataset_record.dataset_id
    ver_id = intake.version_record.version_id

    # Persisted lease with PID & container metadata + heartbeat count tracking
    lease = manager.acquire_lease(
        ds_id,
        ver_id,
        run_id="run_st12_001",
        holder="P4",
        owner_pid=os.getpid(),
        container_name="sbx_run_001",
    )
    assert lease.heartbeat_count == 0
    assert lease.owner_pid == os.getpid()
    assert lease.container_name == "sbx_run_001"

    r1 = manager.renew_lease(lease.lease_id)
    assert r1.heartbeat_count == 1
    r2 = manager.renew_lease(lease.lease_id)
    assert r2.heartbeat_count == 2

    # Create persisted A1 run in non-terminal state
    a1_first = WorkflowStateService(workspace=isolated_workspace)
    snap = a1_first.create_run(
        run_id="run_st12_001",
        correlation_id="corr_st12_001",
        request_id="req_st12_001",
    )
    a1_first.transition_run(
        "run_st12_001",
        to_state=RunState.PLANNING,
        expected_version=snap.sequence_number,
        idempotency_key="step_plan_st12",
        reason="active planning",
    )

    # Simulate old heartbeat timestamp; elapsed time ALONE must not invalidate an active run
    leases_file = isolated_workspace.area_path(WorkspaceArea.DATASETS) / "leases.json"
    old_ts = (datetime.now(UTC) - timedelta(hours=12)).isoformat()
    leases_file.write_text(
        leases_file.read_text(encoding="utf-8").replace(
            r2.last_heartbeat_at.isoformat().replace("+00:00", "Z"), old_ts
        ),
        encoding="utf-8",
    )

    # Restarted A1 probes OS process: alive -> ACTIVE -> lease stays ACTIVE
    a1_restarted_alive = WorkflowStateService(
        workspace=isolated_workspace,
        process_liveness_probe=lambda pid: True,
    )
    assert a1_restarted_alive.get_run_liveness("run_st12_001") == RunLivenessState.ACTIVE
    assert a1_restarted_alive.get_run_liveness("run_nonexistent") == RunLivenessState.MISSING

    restarted_d1 = DatasetManager(isolated_workspace)
    active_list = restarted_d1.reconcile_all_leases(liveness_provider=a1_restarted_alive)
    assert len(active_list) == 1
    assert active_list[0].status == LeaseStatus.ACTIVE

    # Ambiguous probe -> safely stays ACTIVE
    a1_restarted_ambiguous = WorkflowStateService(
        workspace=isolated_workspace,
        process_liveness_probe=lambda pid: None,
    )
    assert a1_restarted_ambiguous.get_run_liveness("run_st12_001") == RunLivenessState.AMBIGUOUS
    still_active = restarted_d1.reconcile_leases(ds_id, liveness_provider=a1_restarted_ambiguous)
    assert still_active[0].status == LeaseStatus.ACTIVE

    # Dead process probe -> TERMINATED -> lease reconciled
    a1_restarted_dead = WorkflowStateService(
        workspace=isolated_workspace,
        process_liveness_probe=lambda pid: False,
    )
    assert a1_restarted_dead.get_run_liveness("run_st12_001") == RunLivenessState.TERMINATED
    reconciled = restarted_d1.reconcile_leases(ds_id, liveness_provider=a1_restarted_dead)
    assert reconciled[0].status == LeaseStatus.RECONCILED_TERMINATED

    # Duplicate release is idempotent
    rel_again = restarted_d1.release_lease(lease.lease_id, reason="duplicate")
    assert rel_again.status == LeaseStatus.RECONCILED_TERMINATED


@pytest.mark.unit
def test_p4_execution_terminator_and_deletion_blocking(
    isolated_workspace: ManagedWorkspace,
) -> None:
    manager = DatasetManager(isolated_workspace)
    intake = manager.ingest_bytes(b"a,y\n1,0\n2,1\n", filename="p4.csv", dataset_name="p4_ds")
    assert intake.dataset_record is not None and intake.version_record is not None
    ds_id = intake.dataset_record.dataset_id
    ver_id = intake.version_record.version_id

    lease = manager.acquire_lease(ds_id, ver_id, run_id="run_p4_01", holder="P4")
    journal = manager.request_deletion(ds_id, scope=DeletionScope.DATASET)

    with pytest.raises(DataError) as exc:
        manager.acquire_lease(ds_id, ver_id, run_id="run_p4_02")
    assert exc.value.error_info.code == DataErrorCode.LEASE_REJECTED.value

    cancel_ev = threading.Event()
    failing_adapter = _StubSandboxAdapter(cleanup_ok=False)
    failing_term = P4ExecutionTerminator(failing_adapter)
    failing_term.register_execution(
        "run_p4_01", container_name="automl_sbx_01", cancel_event=cancel_ev
    )

    class _ActiveProvider:
        def get_run_liveness(self, run_id: str) -> RunLivenessState:
            return RunLivenessState.ACTIVE

    # P4 cleanup failure must NOT allow deletion to proceed
    blocked = manager.advance_deletion(
        journal.deletion_id,
        d4_handler=_ConfirmedD4(),
        e1_handler=_ConfirmedE1(),
        liveness_provider=_ActiveProvider(),
        terminator=failing_term,
    )
    assert cancel_ev.is_set()
    assert blocked.is_complete is False
    assert manager.list_active_leases(ds_id)[0].lease_id == lease.lease_id

    # Once P4 confirms cleanup, deletion completes
    ok_adapter = _StubSandboxAdapter(cleanup_ok=True)
    ok_term = P4ExecutionTerminator(ok_adapter)
    ok_term.register_execution("run_p4_01", container_name="automl_sbx_01")
    done = manager.advance_deletion(
        journal.deletion_id,
        d4_handler=_ConfirmedD4(),
        e1_handler=_ConfirmedE1(),
        liveness_provider=_ActiveProvider(),
        terminator=ok_term,
    )
    assert ok_adapter.cleaned == ["automl_sbx_01"]
    assert done.is_complete is True
    assert not Path(isolated_workspace.area_path(WorkspaceArea.DATASETS) / ds_id).exists()
