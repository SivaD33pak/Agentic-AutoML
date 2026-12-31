"""Section 08 E2E Integration Tests: S3 Artifacts + S1 Workspace + S2 Results + AppTest."""

from __future__ import annotations

import io
import threading
import zipfile
from pathlib import Path

import joblib
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from agentic_automl.artifacts import (
    ArtifactError,
    ArtifactErrorCode,
    ArtifactLifecycleState,
)
from agentic_automl.config import ManagedWorkspace
from agentic_automl.sandbox import (
    EffectiveResourceLimits,
    RawContainerRun,
    SandboxManager,
)
from agentic_automl.sandbox.worker_entry import main as worker_main
from agentic_automl.training import SplitConfig, TrainingController
from agentic_automl.ui import TaskSubmissionDraft, WorkspaceBackendService


class _InProcessOptionAAdapter:
    def check_image_available(self, image: str) -> tuple[bool, str | None]:
        return True, None

    def cleanup_container(self, container_name: str) -> tuple[bool, str | None]:
        return True, None

    def run_container(
        self,
        *,
        container_name: str,
        request,
        input_host_dir: Path,
        output_host_dir: Path,
        dataset_host_file: Path | None,
        cancel_event: threading.Event | None,
    ) -> RawContainerRun:
        argv = [
            "--spec",
            str(input_host_dir / "spec.json"),
            "--profile",
            str(input_host_dir / "profile.json"),
            "--task",
            str(input_host_dir / "task.json"),
            "--output",
            str(output_host_dir / "worker_result.json"),
            "--mode",
            request.policy.worker_mode,
        ]
        if request.job_config is not None:
            argv.extend(["--job-config", str(input_host_dir / "job_config.json")])
        if dataset_host_file is not None:
            argv.extend(["--dataset", str(dataset_host_file)])
        rc = worker_main(argv)
        return RawContainerRun(
            exit_code=rc,
            stdout="ok",
            stderr="",
            duration_seconds=0.02,
            effective_limits=EffectiveResourceLimits(
                cpu_limit=1.0,
                memory_mb=1024,
                disk_mb=256,
                pids_limit=64,
                timeout_seconds=120.0,
                network_disabled=True,
                user="10001:10001",
                read_only_root_fs=True,
                capabilities_dropped=True,
                no_new_privileges=True,
                verified_by_runtime=True,
            ),
        )


def _synthetic_csv_bytes(rows: int = 40) -> bytes:
    lines = ["num_a,num_b,cat_a,target"]
    for i in range(rows):
        lines.append(
            f"{(i % 9) + 1.5},{(i * 2) % 7},{'g1' if i % 2 == 0 else 'g2'},"
            f"{1 if i % 3 == 0 else 0}"
        )
    return "\n".join(lines).encode("utf-8")


@pytest.mark.integration
def test_section08_e2e_workspace_orchestrator_s3_s2_and_apptest(
    isolated_workspace: ManagedWorkspace,
) -> None:
    sbx = SandboxManager(isolated_workspace, adapter=_InProcessOptionAAdapter())
    backend = WorkspaceBackendService(
        isolated_workspace,
        training_controller=TrainingController(sbx),
    )
    try:
        # 1. S1 CSV intake via D1 contract
        intake = backend.ingest_uploaded_csv(_synthetic_csv_bytes(), filename="sec08.csv")
        assert intake.accepted is True
        assert intake.version_record is not None
        ver = intake.version_record

        # 2. Validate & submit run -> A1->M1->M3->M5->S3->E1
        draft = TaskSubmissionDraft(
            dataset_id=ver.dataset_id,
            version_id=ver.version_id,
            objective_original="Classify binary target accurately",
            target_column="target",
            target_confirmed_by_user=True,
            task_hint_override="classification",
            run_final_test=True,
            package_final_artifact=True,
        )
        receipt = backend.submit_run(
            draft,
            idempotency_key="sec08_idem_001",
            run_in_background=False,
            split_config=SplitConfig(n_splits=3),
        )

        # 3. Verify S1 authoritative status & E1 history navigation
        status = backend.get_run_status(receipt.run_id)
        assert status.state == "COMPLETED"
        assert status.packaging_status == "verified"
        assert status.artifact_id is not None

        hist = backend.list_run_history()
        assert hist.total_count == 1
        row = hist.rows[0]
        assert row.run_id == receipt.run_id
        assert row.navigation.results_available is True
        assert row.navigation.report_available is True
        assert row.navigation.artifact_available is True

        # 4. Verify S2 five logical dashboard sections & final-test separation
        dash = backend.get_results_dashboard(receipt.run_id)
        assert dash.run_summary.authoritative_state == "COMPLETED"
        assert dash.run_summary.selected_candidate_id is not None
        assert dash.model_performance.final_test_authorized is True
        assert len(dash.model_performance.final_test_metrics) >= 1
        assert all(
            c.partition_label != "final_test"
            for c in dash.candidate_comparison.comparable_candidates
        )
        assert dash.hpo_history.hpo_available is True

        # 5. Verify M5 report download
        html_rep, json_rep = backend.get_report_content(receipt.run_id)
        assert html_rep is not None and "<html" in html_rep.lower()
        assert json_rep is not None and receipt.run_id in json_rep

        # 6. Verify S3 single shared binary + export + standalone prediction
        arts = backend.list_run_artifacts(receipt.run_id)
        assert len(arts) == 1
        assert arts[0].verified is True
        assert arts[0].lifecycle_state == ArtifactLifecycleState.VERIFIED_AVAILABLE

        bundle = backend.export_verified_artifact(arts[0].artifact_id)
        with zipfile.ZipFile(io.BytesIO(bundle.zip_bytes), "r") as zf:
            pipe_bytes = zf.read("model_pipeline.joblib")
            loaded = joblib.load(io.BytesIO(pipe_bytes))
            sample = pd.DataFrame({"num_a": [2.5], "num_b": [4], "cat_a": ["g1"]})
            pred = loaded.predict(sample)
            assert len(pred) == 1

        # 7. Render real Streamlit AppTest across all 5 pages
        app_path = (
            Path(__file__).resolve().parents[2]
            / "src"
            / "agentic_automl"
            / "ui"
            / "app.py"
        )
        for page_name in (
            "Workspace & Submit",
            "Active Run Monitor",
            "Run History",
            "Results Dashboard",
            "Model Artifacts",
        ):
            at = AppTest.from_file(str(app_path), default_timeout=15.0)
            at.session_state["_backend_service"] = backend
            at.session_state["selected_run_id"] = receipt.run_id
            at.session_state["nav_page"] = page_name
            at.run()
            assert not at.exception, f"AppTest exception on page '{page_name}': {at.exception}"

        # 8. Corrupt stored pipeline byte -> S3 detects corruption and blocks export
        paths = backend.artifact_manager.store.resolve_trusted_unit_paths(arts[0].artifact_id)
        raw = bytearray(paths.pipeline_path.read_bytes())
        raw[0] ^= 0xFF
        paths.pipeline_path.write_bytes(bytes(raw))

        with pytest.raises(ArtifactError) as exc_corrupt:
            backend.export_verified_artifact(arts[0].artifact_id)
        assert exc_corrupt.value.error_info.code == ArtifactErrorCode.EXPORT_FORBIDDEN.value
    finally:
        backend.close()
