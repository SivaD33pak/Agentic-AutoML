"""Tests for S1.4 — E1-Backed Run History, Navigation & UI Resilience (XIV-135)."""

from __future__ import annotations

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import ArtifactKind, ArtifactReference, ChecksumInfo
from agentic_automl.memory import (
    ExperimentRunRecord,
    SafeDatasetDescriptor,
)
from agentic_automl.ui import WorkspaceBackendService


def _desc(ds_id: str = "ds_hist_01", ver: str = "v1") -> SafeDatasetDescriptor:
    return SafeDatasetDescriptor(
        dataset_id=ds_id,
        dataset_version=ver,
        fingerprint_sha256="a" * 64,
        row_count=40,
        column_count=4,
        numerical_count=3,
        categorical_count=0,
    )


@pytest.mark.unit
def test_s1_4_e1_history_empty_partial_deleted_dataset_and_unavailable_service(
    isolated_workspace: ManagedWorkspace,
) -> None:
    backend = WorkspaceBackendService(isolated_workspace)
    try:
        # 1. Empty history
        empty_page = backend.list_run_history()
        assert empty_page.service_available is True
        assert empty_page.total_count == 0
        assert empty_page.rows == ()

        # 2. Populate E1 directly (proving S1 reads E1 rather than keeping a duplicate store)
        repo = backend.experiment_repository
        repo.create_run(
            ExperimentRunRecord(
                run_id="run_hist_ok",
                correlation_id="corr_hist_ok",
                request_id="req_hist_ok",
                task_type="binary_classification",
                objective_sanitized="Predict churn cleanly",
                lifecycle_status="COMPLETED",
                dataset_descriptor=_desc(),
                dataset_reference_available=False,
                selected_candidate_id="cand_1",
            )
        )
        repo.record_artifact_reference(
            _make_report_ref("run_hist_ok")
        )
        repo.create_run(
            ExperimentRunRecord(
                run_id="run_hist_fail",
                correlation_id="corr_hist_fail",
                request_id="req_hist_fail",
                task_type="regression",
                objective_sanitized="Predict price",
                lifecycle_status="FAILED",
                dataset_descriptor=_desc(),
            )
        )

        page1 = backend.list_run_history(limit=1, offset=0)
        assert page1.total_count == 2
        assert len(page1.rows) == 1
        assert page1.has_more is True

        full_page = backend.list_run_history(limit=10, offset=0)
        by_id = {r.run_id: r for r in full_page.rows}
        ok_row = by_id["run_hist_ok"]
        fail_row = by_id["run_hist_fail"]

        assert ok_row.dataset_reference_available is False
        assert ok_row.navigation.report_available is False
        assert ok_row.navigation.artifact_available is False
        assert str(isolated_workspace.root) not in ok_row.model_dump_json()
        assert fail_row.lifecycle_status == "FAILED"
        assert fail_row.navigation.results_available is False

        # 3. Unavailable repository handled gracefully
        repo.close()
        unavail = backend.list_run_history()
        assert unavail.service_available is False
        assert unavail.error_view is not None
    finally:
        backend.close()


def _make_report_ref(run_id: str):
    from agentic_automl.memory import ArtifactAvailabilityState, ExperimentArtifactRecord

    f3 = ArtifactReference(
        artifact_id=f"art_rep_{run_id}",
        kind=ArtifactKind.REPORT_HTML,
        logical_name="report.html",
        run_id=run_id,
        checksum=ChecksumInfo(digest="f" * 64),
        logical_locator=f"artifacts/reports/{run_id}.html",
    )
    return ExperimentArtifactRecord.from_f3_reference(
        f3,
        run_id=run_id,
        availability_state=ArtifactAvailabilityState.UNAVAILABLE,
    )
