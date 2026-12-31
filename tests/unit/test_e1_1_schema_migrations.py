"""Tests for E1.1 — SQLite Schema, Forward Migrations, Transactions & Integrity (XIV-117)."""

from __future__ import annotations

import sqlite3

import pytest
from pydantic import ValidationError

from agentic_automl.agents import RunState
from agentic_automl.config import ManagedWorkspace
from agentic_automl.memory import (
    MIGRATIONS,
    VALID_A1_RUN_STATES,
    ExperimentRepository,
    ExperimentRunRecord,
    MemoryError,
    MemoryErrorCode,
    Migration,
    SafeDatasetDescriptor,
    apply_migrations,
    get_current_schema_version,
)


def _sample_descriptor() -> SafeDatasetDescriptor:
    return SafeDatasetDescriptor(
        dataset_id="ds_e11_001",
        dataset_version="v1",
        fingerprint_sha256="a" * 64,
        row_count=100,
        column_count=6,
        numerical_count=4,
        categorical_count=1,
    )


@pytest.mark.unit
def test_fresh_schema_migrations_integrity_and_a1_status_alignment(
    isolated_workspace: ManagedWorkspace,
) -> None:
    assert {state.value for state in RunState} == VALID_A1_RUN_STATES

    repo = ExperimentRepository(isolated_workspace)
    try:
        report = repo.verify_integrity()
        assert report.passed is True
        assert report.schema_version == len(MIGRATIONS)
        assert report.sqlite_integrity_ok is True
        assert report.foreign_key_violations == 0

        # Sequential forward migration v1 -> v2 succeeds
        conn = sqlite3.connect(str(repo.db_path), isolation_level=None)
        try:
            v2 = Migration(
                version=2,
                name="add_notes_col",
                sql="ALTER TABLE experiment_runs ADD COLUMN note TEXT;",
            )
            applied = apply_migrations(conn, migrations=(*MIGRATIONS, v2))
            assert applied == (2,)
            assert get_current_schema_version(conn) == 2
        finally:
            conn.close()

        # Failing migration rolls back cleanly without advancing schema_version
        conn2 = sqlite3.connect(str(repo.db_path), isolation_level=None)
        try:
            bad_v3 = Migration(
                version=3,
                name="bad_migration",
                sql="CREATE TABLE tmp_good (id TEXT); INVALID SQL SYNTAX HERE;",
            )
            with pytest.raises(MemoryError) as exc:
                apply_migrations(conn2, migrations=(*MIGRATIONS, bad_v3))
            assert exc.value.error_info.code == MemoryErrorCode.MIGRATION_FAILED.value
            assert get_current_schema_version(conn2) == 2
            row = conn2.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='tmp_good'"
            ).fetchone()
            assert row is None
        finally:
            conn2.close()
    finally:
        repo.close()


@pytest.mark.unit
def test_transactions_rollback_duplicate_rejection_and_invalid_status(
    isolated_workspace: ManagedWorkspace,
) -> None:
    repo = ExperimentRepository(isolated_workspace)
    try:
        desc = _sample_descriptor()

        # Invalid A1 lifecycle status is rejected by schema & update_run_status
        with pytest.raises(ValidationError):
            ExperimentRunRecord(
                run_id="run_bad_status",
                correlation_id="corr_e11_001",
                request_id="req_e11_001",
                task_type="binary_classification",
                objective_sanitized="Predict churn",
                lifecycle_status="BOGUS_STATUS",
                dataset_descriptor=desc,
            )

        run_rec = ExperimentRunRecord(
            run_id="run_e11_001",
            correlation_id="corr_e11_001",
            request_id="req_e11_001",
            task_type="binary_classification",
            objective_sanitized="Predict churn",
            lifecycle_status="INITIALIZED",
            dataset_descriptor=desc,
        )
        repo.create_run(run_rec)

        # Duplicate run_id fails relational PK integrity
        with pytest.raises(MemoryError) as dup_exc:
            repo.create_run(run_rec)
        assert dup_exc.value.error_info.code == MemoryErrorCode.INTEGRITY_FAILED.value

        # Partial write inside record_transaction rolls back completely
        with pytest.raises(MemoryError):
            def _partial_fail(tx_repo: ExperimentRepository) -> None:
                tx_repo.create_run(
                    run_rec.model_copy(update={"run_id": "run_e11_tx_rollback"})
                )
                raise RuntimeError("simulated mid-transaction crash")

            repo.record_transaction(_partial_fail)

        with pytest.raises(MemoryError) as not_found:
            repo.get_run("run_e11_tx_rollback")
        assert not_found.value.error_info.code == MemoryErrorCode.NOT_FOUND.value

        # update_run_status validates A1 state
        with pytest.raises(MemoryError) as bad_upd:
            repo.update_run_status("run_e11_001", lifecycle_status="NOT_A_STATE")
        assert bad_upd.value.error_info.code == MemoryErrorCode.INVALID_LIFECYCLE_STATUS.value
    finally:
        repo.close()
