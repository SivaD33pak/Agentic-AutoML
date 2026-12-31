"""Tests for S1.1 — Streamlit Workspace & Validated Task Submission (XIV-132)."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import DataErrorCode
from agentic_automl.sandbox import (
    EffectiveResourceLimits,
    RawContainerRun,
    SandboxManager,
)
from agentic_automl.sandbox.worker_entry import main as worker_main
from agentic_automl.training import SplitConfig, TrainingController
from agentic_automl.ui import TaskSubmissionDraft, WorkspaceBackendService


class _InProcessAdapter:
    def check_image_available(self, image: str) -> tuple[bool, str | None]:
        return True, None

    def cleanup_container(self, container_name: str) -> tuple[bool, str | None]:
        return True, None

    def run_container(
        self,
        *,
        container_name: str,
        request: object,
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
            duration_seconds=0.01,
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


def _sample_csv_bytes(rows: int = 24) -> bytes:
    lines = ["f1,f2,target"]
    for i in range(rows):
        lines.append(f"{float(i % 7) + 1.0},{(i * 3) % 5},{1 if i % 3 == 0 else 0}")
    return "\n".join(lines).encode("utf-8")


@pytest.mark.unit
def test_s1_1_d1_delegated_validation_budget_and_idempotent_submission(
    isolated_workspace: ManagedWorkspace,
) -> None:
    sbx = SandboxManager(isolated_workspace, adapter=_InProcessAdapter())
    backend = WorkspaceBackendService(
        isolated_workspace,
        training_controller=TrainingController(sbx),
    )
    try:
        budget = backend.get_budget_visibility()
        assert budget.max_candidates >= 1
        assert budget.run_timeout_seconds > 0

        intake = backend.ingest_uploaded_csv(_sample_csv_bytes(), filename="ws_test.csv")
        assert intake.accepted is True
        assert intake.version_record is not None
        ver = intake.version_record

        # 1. Invalid target column fails strictly via D1 contract (no competing UI validator)
        bad_draft = TaskSubmissionDraft(
            dataset_id=ver.dataset_id,
            version_id=ver.version_id,
            objective_original="Classify target",
            target_column="nonexistent_col",
            target_confirmed_by_user=True,
        )
        bad_val = backend.validate_and_normalize_task(bad_draft)
        assert bad_val.valid is False
        assert bad_val.error is not None
        assert bad_val.error.code == DataErrorCode.INVALID_TARGET.value

        # 2. Unsupported task (clustering) rejected via D1 contract
        unsup_draft = TaskSubmissionDraft(
            dataset_id=ver.dataset_id,
            version_id=ver.version_id,
            objective_original="Run k-means clustering on these samples",
            target_column="target",
            target_confirmed_by_user=True,
        )
        unsup_val = backend.validate_and_normalize_task(unsup_draft)
        assert unsup_val.valid is False
        assert unsup_val.error is not None
        assert unsup_val.error.code == DataErrorCode.UNSUPPORTED_OBJECTIVE.value

        # 3. Valid submission correlates request_id and run_id & deduplicates repeat clicks
        good_draft = TaskSubmissionDraft(
            dataset_id=ver.dataset_id,
            version_id=ver.version_id,
            objective_original="Classify binary target accurately",
            target_column="target",
            target_confirmed_by_user=True,
            task_hint_override="classification",
            package_final_artifact=False,
        )
        good_val = backend.validate_and_normalize_task(good_draft, request_id="req_s11_001")
        assert good_val.valid is True
        assert "Local-only MVP" in good_val.privacy_notice

        rec1 = backend.submit_run(
            good_draft,
            idempotency_key="click_once_001",
            request_id="req_s11_001",
            run_in_background=False,
            split_config=SplitConfig(n_splits=3),
        )
        rec2 = backend.submit_run(
            good_draft,
            idempotency_key="click_once_001",
            request_id="req_s11_001",
            run_in_background=False,
        )
        assert rec1.deduplicated is False
        assert rec2.deduplicated is True
        assert rec1.run_id == rec2.run_id
        assert rec1.request_id == "req_s11_001"
    finally:
        backend.close()
