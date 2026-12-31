"""Tests for M3.4 — Final-Test Authorization, Selection Lock & Handoff (XIV-103)."""

from __future__ import annotations

import csv
import threading
from pathlib import Path

import numpy as np
import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.evaluation import (
    ModelSelector,
    SelectionError,
    SelectionErrorCode,
    SelectionPolicy,
)
from agentic_automl.pipelines import PipelineTaskType
from agentic_automl.sandbox import (
    EffectiveResourceLimits,
    RawContainerRun,
    SandboxManager,
    SandboxSettings,
)
from agentic_automl.sandbox.worker_entry import main as worker_main
from agentic_automl.training import (
    MetricDirection,
    PartitionLabel,
    TrainingController,
    TrainingJobRequest,
    TrainingJobStatus,
    build_baseline_pipeline_spec,
)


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


def test_m3_locks_selection_authorizes_final_test_and_forbids_reopening(
    isolated_workspace: ManagedWorkspace,
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "m3_4.csv"
    rng = np.random.default_rng(21)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x1", "x2", "target"])
        for i in range(60):
            x1 = float(rng.normal(2.0 if i % 2 == 0 else -2.0, 0.7))
            w.writerow([round(x1, 4), round(float(rng.normal()), 4), i % 2])

    dm = DatasetManager(isolated_workspace)
    ver = dm.ingest_local_path(csv_path).version_record
    assert ver is not None
    prof = DatasetProfiler().profile_dataset(
        dm, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="target"
    )
    req = build_normalized_request(
        request_id="req_m3_4",
        version_record=ver,
        objective_original="Predict target maximizing f1",
        target_column="target",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, prof)
    spec = build_baseline_pipeline_spec(prof, task, candidate_id="cand_sel", run_id="run_m3_4")

    ctrl = TrainingController(
        SandboxManager(isolated_workspace, SandboxSettings(), adapter=_InProcessAdapter())
    )
    dev_env = ctrl.execute_job(
        TrainingJobRequest(
            run_id="run_m3_4",
            experiment_id="exp_sel",
            candidate_id="cand_sel",
            correlation_id="corr_m3_4",
            spec=spec,
            dataset_reference=ver.to_f3_reference(),
            target_column="target",
            task_type=PipelineTaskType.BINARY_CLASSIFICATION,
            primary_metric="f1",
        ),
        dataset_profile=prof,
        task_assessment=task,
        dataset_relative_path=ver.storage_locator,
    )
    assert dev_env.training_result is not None

    selector = ModelSelector()
    sel = selector.compare_and_select(
        run_id="run_m3_4",
        correlation_id="corr_m3_4",
        dataset_reference=ver.to_f3_reference(),
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        policy=SelectionPolicy(primary_metric="f1", direction=MetricDirection.MAXIMIZE),
        training_results=[dev_env.training_result],
    )
    assert sel.selection_locked is True
    assert sel.final_test_authorization is not None

    final_sel = selector.authorize_and_run_final_test(
        sel,
        selected_spec=spec,
        training_controller=ctrl,
        dataset_profile=prof,
        task_assessment=task,
        dataset_relative_path=ver.storage_locator,
    )
    assert final_sel.final_test_completed is True
    assert final_sel.final_test_result is not None
    assert final_sel.final_test_result.status == TrainingJobStatus.SUCCEEDED
    assert final_sel.final_test_result.metric_identity is not None
    assert (
        final_sel.final_test_result.metric_identity.partition_label
        == PartitionLabel.FINAL_TEST
    )

    # Re-running final test or reopening selection must raise SELECTION_LOCKED.
    with pytest.raises(SelectionError) as exc_info:
        selector.authorize_and_run_final_test(
            final_sel,
            selected_spec=spec,
            training_controller=ctrl,
            dataset_profile=prof,
            task_assessment=task,
            dataset_relative_path=ver.storage_locator,
        )
    assert exc_info.value.error_info.code == SelectionErrorCode.SELECTION_LOCKED.value
