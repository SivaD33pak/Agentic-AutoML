"""Tests for E1.4 — Bounded Query APIs, Privacy Filtering, Idempotency & Recovery (XIV-120)."""

from __future__ import annotations

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import EventCategory, RunEvent
from agentic_automl.data import RunLivenessState
from agentic_automl.memory import (
    ExperimentRepository,
    ExperimentRunRecord,
    MemoryAccessContext,
    MemoryError,
    MemoryErrorCode,
    MemoryPrivacyScope,
    SafeDatasetDescriptor,
)


def _descriptor(ds_id: str = "ds_e14_001", ver: str = "v1") -> SafeDatasetDescriptor:
    return SafeDatasetDescriptor(
        dataset_id=ds_id,
        dataset_version=ver,
        fingerprint_sha256="1" * 64,
        row_count=80,
        column_count=5,
        numerical_count=4,
        categorical_count=0,
    )


@pytest.mark.unit
def test_paginated_queries_privacy_filtering_and_idempotent_events(
    isolated_workspace: ManagedWorkspace,
) -> None:
    repo = ExperimentRepository(isolated_workspace)
    try:
        alice_priv = MemoryAccessContext(user_id="alice", project_id="proj_a")
        bob_priv = MemoryAccessContext(user_id="bob", project_id="proj_b")
        bob_shared = MemoryAccessContext(
            user_id="bob",
            project_id="proj_b",
            allow_shared=True,
            permitted_shared_users=("alice",),
        )

        # Alice private run
        repo.create_run(
            ExperimentRunRecord(
                run_id="run_alice_priv",
                correlation_id="corr_1",
                request_id="req_1",
                task_type="binary_classification",
                objective_sanitized="Private run",
                lifecycle_status="COMPLETED",
                dataset_descriptor=_descriptor(),
                privacy_scope=MemoryPrivacyScope.PRIVATE,
                owner_user_id="alice",
                project_id="proj_a",
            )
        )
        # Alice shared sanitized run
        repo.create_run(
            ExperimentRunRecord(
                run_id="run_alice_shared",
                correlation_id="corr_2",
                request_id="req_2",
                task_type="binary_classification",
                objective_sanitized="Shared sanitized run",
                lifecycle_status="COMPLETED",
                dataset_descriptor=_descriptor(),
                privacy_scope=MemoryPrivacyScope.SHARED_SANITIZED,
                owner_user_id="alice",
                project_id="proj_a",
                d4_sanitized=True,
                d4_sharing_permitted=True,
            )
        )
        # Alice shared run missing D4 sanitization -> excluded on uncertain/unverified sharing
        repo.create_run(
            ExperimentRunRecord(
                run_id="run_alice_unsanitized",
                correlation_id="corr_3",
                request_id="req_3",
                task_type="binary_classification",
                objective_sanitized="Unsanitized run",
                lifecycle_status="COMPLETED",
                dataset_descriptor=_descriptor(),
                privacy_scope=MemoryPrivacyScope.SHARED_SANITIZED,
                owner_user_id="alice",
                project_id="proj_a",
                d4_sanitized=False,
                d4_sharing_permitted=True,
            )
        )

        # Bob without shared permission sees nothing
        assert repo.list_runs(access_context=bob_priv).total_count == 0
        with pytest.raises(MemoryError) as denied:
            repo.get_run("run_alice_priv", access_context=bob_priv)
        assert denied.value.error_info.code == MemoryErrorCode.PRIVACY_VIOLATION.value

        # Bob with permitted shared access sees ONLY D4-sanitized & D4-permitted shared run
        shared_page = repo.list_runs(access_context=bob_shared)
        assert [r.run_id for r in shared_page.runs] == ["run_alice_shared"]

        # Alice pagination
        p1 = repo.list_runs(access_context=alice_priv, limit=2, offset=0)
        p2 = repo.list_runs(access_context=alice_priv, limit=2, offset=2)
        assert p1.total_count == 3 and p1.has_more is True and len(p1.runs) == 2
        assert len(p2.runs) == 1 and p2.has_more is False

        # Idempotent event ingestion
        ev = RunEvent(
            event_type="a1.run.completed",
            category=EventCategory.WORKFLOW,
            producer="A1",
            run_id="run_alice_priv",
            correlation_id="corr_1",
        )
        _, ins1 = repo.record_run_event(ev, idempotency_key="idem_key_001")
        _, ins2 = repo.record_run_event(ev, idempotency_key="idem_key_001")
        assert ins1 is True
        assert ins2 is False
        assert len(repo.query_events("run_alice_priv", access_context=alice_priv)) == 1
    finally:
        repo.close()


@pytest.mark.unit
def test_interrupted_run_reconciliation_via_a1_liveness(
    isolated_workspace: ManagedWorkspace,
) -> None:
    repo = ExperimentRepository(isolated_workspace)
    try:
        for rid in ("run_rec_done", "run_rec_dead", "run_rec_ambig"):
            repo.create_run(
                ExperimentRunRecord(
                    run_id=rid,
                    correlation_id=f"corr_{rid}",
                    request_id=f"req_{rid}",
                    task_type="regression",
                    objective_sanitized="Interrupted run",
                    lifecycle_status="EXECUTING_CANDIDATES",
                    dataset_descriptor=_descriptor(),
                )
            )

        class _Provider:
            def get_run_liveness(self, run_id: str) -> RunLivenessState:
                return {
                    "run_rec_done": RunLivenessState.COMPLETED,
                    "run_rec_dead": RunLivenessState.TERMINATED,
                    "run_rec_ambig": RunLivenessState.AMBIGUOUS,
                }[run_id]

        updated = repo.reconcile_interrupted_runs(_Provider())
        assert set(updated) == {"run_rec_done", "run_rec_dead"}
        assert repo.get_run("run_rec_done").lifecycle_status == "COMPLETED"
        assert repo.get_run("run_rec_dead").lifecycle_status == "FAILED"
        # Ambiguous run is NOT guessed terminal
        assert repo.get_run("run_rec_ambig").lifecycle_status == "EXECUTING_CANDIDATES"
    finally:
        repo.close()
