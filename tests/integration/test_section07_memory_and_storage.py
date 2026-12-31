"""Section 07 + ST1.2–ST1.4 End-to-End Integration Tests: E1/E2/E3 + A1–A4 + D1/D4."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import pytest

from agentic_automl.agents import AgentSettings, AutoMLOrchestrator, RunState
from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import (
    DatasetLifecycleState,
    DatasetManager,
    DatasetProfiler,
    DeletionScope,
    ExternalAckStatus,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.memory import (
    EvaluationStage,
    ExperienceAwarePlanner,
    ExperimentRepository,
    MemoryAccessContext,
)
from agentic_automl.privacy import PrivacyController
from agentic_automl.sandbox import (
    EffectiveResourceLimits,
    RawContainerRun,
    SandboxManager,
    SandboxSettings,
)
from agentic_automl.sandbox.worker_entry import main as worker_main
from agentic_automl.training import SplitConfig, TrainingController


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


def _ingest_and_prepare(
    dm: DatasetManager,
    priv_ctrl: PrivacyController,
    *,
    name: str,
    rows: int = 36,
    req_id: str,
):
    lines = ["f1,f2,email,target"]
    for i in range(rows):
        lines.append(
            f"{(i % 9) + 1.5},{(i * 2) % 7},"
            f"synthetic{i:02d}@example.test,{1 if (i % 3 == 0) else 0}"
        )
    intake = dm.ingest_bytes(
        "\n".join(lines).encode("utf-8"),
        filename=f"{name}.csv",
        dataset_name=name,
    )
    ver = intake.version_record
    assert ver is not None
    profile = DatasetProfiler().profile_dataset(
        dm, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="target"
    )
    user_req = build_normalized_request(
        request_id=req_id,
        version_record=ver,
        objective_original="Predict target maximizing f1",
        target_column="target",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(user_req, profile)
    priv = priv_ctrl.assess_and_sanitize(
        dataset_id=ver.dataset_id, version_id=ver.version_id, profile=profile
    )
    return ver, profile, user_req, task, priv


@pytest.mark.integration
def test_section07_memory_loop_ablation_and_coordinated_deletion(
    isolated_workspace: ManagedWorkspace,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    dm = DatasetManager(isolated_workspace)
    priv_ctrl = PrivacyController(isolated_workspace, dm)
    sbx = SandboxManager(
        isolated_workspace, settings=SandboxSettings(), adapter=_InProcessOptionAAdapter()
    )
    tc = TrainingController(sbx)
    repo = ExperimentRepository(isolated_workspace)

    try:
        e3 = ExperienceAwarePlanner(repository=repo)
        orch = AutoMLOrchestrator(
            workspace=isolated_workspace,
            settings=AgentSettings(a1_max_candidates=2, a1_max_total_experiments=8),
            privacy_controller=priv_ctrl,
            training_controller=tc,
            experiment_repository=repo,
            experience_planner=e3,
        )
        access_ctx = MemoryAccessContext(user_id="researcher_1", project_id="proj_main")

        # Run 1: No history yet -> fallback_no_history -> persisted to E1 (incl. final_test)
        v1, p1, req1, t1, priv1 = _ingest_and_prepare(
            dm, priv_ctrl, name="ds_wave6_r1", req_id="req_w6_001"
        )
        run1 = orch.run_workflow(
            run_id="run_w6_001",
            correlation_id="corr_w6_001",
            user_request=req1,
            dataset_profile=p1,
            task_assessment=t1,
            privacy_assessment=priv1,
            dataset_relative_path=v1.storage_locator,
            dataset_manager=dm,
            split_config=SplitConfig(n_splits=3),
            run_final_test=True,
            generate_report=True,
            access_context=access_ctx,
        )
        assert run1.state == RunState.COMPLETED
        assert run1.diagnostics["memory_mode"] == "fallback_no_history"
        assert run1.diagnostics["e1_persisted"] is True

        # E1 preserves both pre-selection and FINAL_TEST metrics, but default query hides FINAL_TEST
        r1_pre_metrics = repo.query_metrics(run_id="run_w6_001", access_context=access_ctx)
        r1_all_metrics = repo.query_metrics(
            run_id="run_w6_001", exclude_final_test=False, access_context=access_ctx
        )
        assert all(m.evaluation_stage != EvaluationStage.FINAL_TEST for m in r1_pre_metrics)
        assert any(m.evaluation_stage == EvaluationStage.FINAL_TEST for m in r1_all_metrics)

        # Run 2: Similar dataset -> E2 retrieves Run 1, E3 guides A2/A3, traces persisted
        v2, p2, req2, t2, priv2 = _ingest_and_prepare(
            dm, priv_ctrl, name="ds_wave6_r2", rows=40, req_id="req_w6_002"
        )
        run2 = orch.run_workflow(
            run_id="run_w6_002",
            correlation_id="corr_w6_002",
            user_request=req2,
            dataset_profile=p2,
            task_assessment=t2,
            privacy_assessment=priv2,
            dataset_relative_path=v2.storage_locator,
            dataset_manager=dm,
            split_config=SplitConfig(n_splits=3),
            generate_report=False,
            access_context=access_ctx,
        )
        assert run2.state == RunState.COMPLETED
        assert run2.diagnostics["memory_mode"] == "active"
        assert repo.query_influence_traces("run_w6_002", access_context=access_ctx)

        # Run 3: Ablation mode (disable_memory_influence=True) runs cleanly from scratch
        run3 = orch.run_workflow(
            run_id="run_w6_003",
            correlation_id="corr_w6_003",
            user_request=req2,
            dataset_profile=p2,
            task_assessment=t2,
            privacy_assessment=priv2,
            dataset_relative_path=v2.storage_locator,
            dataset_manager=dm,
            split_config=SplitConfig(n_splits=3),
            generate_report=False,
            access_context=access_ctx,
            disable_memory_influence=True,
        )
        assert run3.state == RunState.COMPLETED
        assert run3.diagnostics["memory_mode"] == "ablation_disabled"
        assert run3.diagnostics["ablation_disabled"] is True

        # Coordinated ST1.2-ST1.4 deletion of Dataset 1 after runs finished
        reconciled = dm.reconcile_all_leases(liveness_provider=orch.state_service)
        assert reconciled == ()  # lease already released cleanly by orchestrator

        journal = dm.request_deletion(v1.dataset_id, scope=DeletionScope.DATASET)
        deleted = dm.advance_deletion(
            journal.deletion_id,
            d4_handler=priv_ctrl,
            e1_handler=repo,
            liveness_provider=orch.state_service,
        )
        assert deleted.is_complete is True
        assert deleted.lifecycle_state == DatasetLifecycleState.DELETED
        assert deleted.d4_mapping_ack.status == ExternalAckStatus.CONFIRMED
        assert deleted.e1_history_ack.status == ExternalAckStatus.CONFIRMED

        # Run 1 historical records & exact version reference stay intact, marked unavailable
        r1_after = repo.get_run("run_w6_001", access_context=access_ctx)
        assert r1_after.dataset_descriptor.dataset_version == v1.version_id
        assert r1_after.dataset_reference_available is False
        assert len(repo.query_metrics(run_id="run_w6_001", access_context=access_ctx)) > 0

        # Zero raw PII or alias mappings anywhere in SQLite or logs
        db_text = repo.db_path.read_bytes().decode("utf-8", errors="ignore")
        assert "synthetic00@example.test" not in db_text
        assert "alias_to_original" not in db_text
        assert "synthetic00@example.test" not in caplog.text
    finally:
        repo.close()
