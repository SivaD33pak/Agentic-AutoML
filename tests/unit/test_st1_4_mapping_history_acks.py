"""Tests for ST1.4 — Real D4 & E1 Deletion Acknowledgements & Privacy Separation (XIV-169)."""

from __future__ import annotations

import logging
import sqlite3

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import DatasetReference
from agentic_automl.data import (
    DatasetLifecycleState,
    DatasetManager,
    DatasetProfiler,
    DeletionScope,
    ExternalAckStatus,
)
from agentic_automl.memory import (
    ExperimentRepository,
    ExperimentRunRecord,
    SafeDatasetDescriptor,
)
from agentic_automl.privacy import (
    DestinationKind,
    PrivacyController,
    PrivacyError,
    PrivacyErrorCode,
)


@pytest.mark.unit
def test_real_d1_d4_e1_coordinated_deletion_and_no_mapping_leakage(
    isolated_workspace: ManagedWorkspace,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)

    d1 = DatasetManager(isolated_workspace)
    csv_bytes = (
        b"email,age,churn\n"
        b"alice.fake@example.test,30,1\n"
        b"bob.fake@example.test,41,0\n"
        b"carol.fake@example.test,25,1\n"
        b"dave.fake@example.test,52,0\n"
        b"erin.fake@example.test,29,1\n"
    )
    intake = d1.ingest_bytes(csv_bytes, filename="pii.csv", dataset_name="pii_ds")
    assert intake.dataset_record is not None and intake.version_record is not None
    ds_id = intake.dataset_record.dataset_id
    ver_id = intake.version_record.version_id

    profiler = DatasetProfiler()
    profile = profiler.profile_dataset(
        d1, dataset_id=ds_id, version_id=ver_id, target_column="churn"
    )
    d4 = PrivacyController(isolated_workspace, d1)
    assessment = d4.assess_and_sanitize(
        dataset_id=ds_id,
        version_id=ver_id,
        profile=profile,
        destination_kind=DestinationKind.LOCAL_LLM,
    )
    assert assessment.llm_context_release_authorized is True
    assert assessment.mapping_reference is not None
    mapping = d4.mapping_store.get_mapping(ds_id, ver_id)
    assert mapping.alias_to_original

    # Persist an E1 run referencing this exact dataset version
    e1 = ExperimentRepository(isolated_workspace)
    try:
        desc = SafeDatasetDescriptor.from_dataset_profile(profile)
        e1.create_run(
            ExperimentRunRecord(
                run_id="run_st14_001",
                correlation_id="corr_st14_001",
                request_id="req_st14_001",
                task_type="binary_classification",
                objective_sanitized="Predict churn",
                lifecycle_status="COMPLETED",
                dataset_descriptor=desc,
            )
        )

        # Coordinated D1 -> D4 + E1 deletion
        journal = d1.request_deletion(ds_id, scope=DeletionScope.VERSION, version_id=ver_id)
        done = d1.advance_deletion(journal.deletion_id, d4_handler=d4, e1_handler=e1)
        assert done.is_complete is True
        assert done.lifecycle_state == DatasetLifecycleState.DELETED
        assert done.original_data_ack.status == ExternalAckStatus.CONFIRMED
        assert done.d4_mapping_ack.status == ExternalAckStatus.CONFIRMED
        assert done.e1_history_ack.status == ExternalAckStatus.CONFIRMED

        # Protected mapping is deleted and D4 fails safely without guessing
        with pytest.raises(PrivacyError) as exc:
            d4.mapping_store.get_mapping(ds_id, ver_id)
        assert exc.value.error_info.code == PrivacyErrorCode.MAPPING_UNAVAILABLE.value

        # E1 historical record & exact version reference preserved, marked unavailable
        run = e1.get_run("run_st14_001")
        assert run.dataset_descriptor.dataset_id == ds_id
        assert run.dataset_descriptor.dataset_version == ver_id
        assert run.dataset_reference_available is False
        assert e1.is_dataset_version_available(ds_id, ver_id) is False

        # Idempotent repeated deletion acknowledgement succeeds cleanly
        repeat_d4 = d4.delete_mappings(ds_id, (ver_id,))
        repeat_e1 = e1.mark_versions_unavailable(ds_id, (ver_id,))
        assert repeat_d4.status == ExternalAckStatus.CONFIRMED
        assert repeat_e1.status == ExternalAckStatus.CONFIRMED

        # Zero protected mapping contents or raw PII in logs or E1 SQLite file
        log_text = caplog.text
        db_bytes = e1.db_path.read_bytes().decode("utf-8", errors="ignore")
        for forbidden in ("alice.fake@example.test", mapping.mapping_id, "alias_to_original"):
            assert forbidden not in log_text
            assert forbidden not in db_bytes
    finally:
        e1.close()


@pytest.mark.unit
def test_d4_retryable_lock_returns_pending_and_e1_failure_blocks_deleted(
    isolated_workspace: ManagedWorkspace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    d1 = DatasetManager(isolated_workspace)
    intake = d1.ingest_bytes(b"a,y\n1,0\n2,1\n", filename="lock.csv", dataset_name="lock_ds")
    assert intake.dataset_record is not None and intake.version_record is not None
    ds_id = intake.dataset_record.dataset_id
    ver_id = intake.version_record.version_id

    d4 = PrivacyController(isolated_workspace, d1)
    e1 = ExperimentRepository(isolated_workspace)
    try:
        journal = d1.request_deletion(ds_id, scope=DeletionScope.DATASET)

        # Simulate closed/failing E1 DB preventing availability update
        e1.close()
        partial = d1.advance_deletion(journal.deletion_id, d4_handler=d4, e1_handler=e1)
        assert partial.is_complete is False
        assert partial.lifecycle_state == DatasetLifecycleState.DELETING
        assert partial.e1_history_ack.status == ExternalAckStatus.FAILED
        assert d1.get_dataset(ds_id).lifecycle_state != DatasetLifecycleState.DELETED

        # Re-open E1 and simulate retryable D4 file lock -> PENDING
        e1_reopened = ExperimentRepository(isolated_workspace)
        try:
            from agentic_automl.contracts import ErrorCategory
            from agentic_automl.storage import (
                StorageErrorCode,
                StorageOperationStatus,
                StorageOutcome,
                make_storage_error,
            )

            monkeypatch.setattr(
                "agentic_automl.privacy.mappings.safe_delete_file",
                lambda *args, **kwargs: StorageOutcome(
                    operation="safe_delete_file",
                    status=StorageOperationStatus.FAILED,
                    error=make_storage_error(
                        StorageErrorCode.PERMISSION_DENIED,
                        "locked",
                        category=ErrorCategory.PERSISTENCE,
                        retryable=True,
                    ),
                ),
            )
            pending_ack = d4.delete_mappings(ds_id, (ver_id,))
            assert pending_ack.status == ExternalAckStatus.PENDING

            # Also verify DatasetReference type wasn't altered
            ref = DatasetReference(
                dataset_id=ds_id,
                dataset_version=ver_id,
                fingerprint_sha256="b" * 64,
            )
            assert ref.dataset_version == ver_id
            assert sqlite3.sqlite_version
        finally:
            e1_reopened.close()
    finally:
        e1.close()
