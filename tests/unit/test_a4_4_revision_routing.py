"""Tests for A4.4 — A1 Revision Routing & Bounded Feedback Loop (XIV-63)."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from agentic_automl.agents import (
    AgentError,
    AgentErrorCode,
    AutoMLOrchestrator,
    DeadlineManager,
    ExperimentOutcomeInput,
    ExperimentPlanner,
    PlanGenerationRequest,
    PlanningContext,
    RevisionDecisionType,
    RevisionRoutingPath,
    RunBudgetManager,
    RunBudgetPolicy,
)
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.privacy import PrivacyController
from agentic_automl.sandbox import (
    EffectiveResourceLimits,
    ExecutionOutcomeStatus,
    RawContainerRun,
    SandboxManager,
    SandboxSettings,
)
from agentic_automl.sandbox.worker_entry import main as worker_main
from agentic_automl.training import SplitConfig, TrainingController, TrainingJobStatus


class _InProcessM1Adapter:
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


def _setup_env(isolated_workspace, synthetic_classification_csv):
    dm = DatasetManager(isolated_workspace)
    intake = dm.ingest_local_path(synthetic_classification_csv)
    ver = intake.version_record
    assert ver is not None
    profile = DatasetProfiler().profile_dataset(
        dm,
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        target_column="churn",
    )
    req = build_normalized_request(
        request_id="req_a44_001",
        version_record=ver,
        objective_original="Predict churn",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, profile)
    priv = PrivacyController(isolated_workspace, dm).assess_and_sanitize(
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        profile=profile,
    )
    ctx = PlanningContext(
        user_request=req,
        dataset_profile=profile,
        task_assessment=task,
        privacy_assessment=priv,
    )
    plans = ExperimentPlanner().generate_plans(
        ctx,
        PlanGenerationRequest(
            run_id="run_a44_001",
            request_id="req_a44_001",
            correlation_id="corr_a44_001",
            authorized_allowance=3,
            a1_approval_id="a1_app_001",
        ),
    ).valid_plans
    sbx = SandboxManager(
        isolated_workspace,
        settings=SandboxSettings(),
        adapter=_InProcessM1Adapter(),
    )
    tc = TrainingController(sbx)
    orch = AutoMLOrchestrator(workspace=isolated_workspace, training_controller=tc)
    return orch, ctx, ver.storage_locator, plans


@pytest.mark.unit
def test_a1_routes_both_path_a_and_path_b_through_p4_and_enforces_revision_cap(
    isolated_workspace, synthetic_classification_csv
) -> None:
    orch, ctx, rel_path, plans = _setup_env(isolated_workspace, synthetic_classification_csv)
    rf_plan = next(p for p in plans if p.model.estimator.component_id == "clf_random_forest")

    budget_mgr = RunBudgetManager(
        RunBudgetPolicy(
            budget_id="bud_a44_001",
            run_timeout_seconds=120.0,
            max_candidates=5,
            max_total_experiments=10,
            max_revisions=2,
        )
    )
    deadline = DeadlineManager(run_timeout_seconds=120.0)

    # Path A: Overfit RF -> A4 REFINE -> A1 -> P1-P3 -> P4 -> M1
    overfit_outcome = ExperimentOutcomeInput(
        run_id="run_a44_001",
        correlation_id="corr_a44_001",
        candidate_id="cand_rf_01",
        plan_id=rf_plan.plan_id,
        training_status=TrainingJobStatus.SUCCEEDED,
        sandbox_status=ExecutionOutcomeStatus.SUCCEEDED,
        estimator_id="clf_random_forest",
        primary_metric_name="f1",
        primary_score=0.65,
        train_primary_score=0.98,
        overfit_gap=0.33,
        overfit_warning=True,
    )
    res_a = orch.route_a4_revision(
        run_id="run_a44_001",
        correlation_id="corr_a44_001",
        outcome=overfit_outcome,
        current_plan=rf_plan,
        planning_context=ctx,
        dataset_relative_path=rel_path,
        budget_mgr=budget_mgr,
        deadline=deadline,
        split_config=SplitConfig(n_splits=3),
    )
    assert res_a.proposal.decision == RevisionDecisionType.REFINE
    assert res_a.proposal.routing_path == RevisionRoutingPath.PATH_A_TARGETED_ADJUSTMENT
    assert len(res_a.training_results) == 1
    assert res_a.training_results[0].same_pipeline_object_verified is True

    # Path B: Poor performance -> A4 REPLACE -> A1 -> A2 -> A3 -> P1-P3 -> P4 -> M1
    poor_outcome = ExperimentOutcomeInput(
        run_id="run_a44_001",
        correlation_id="corr_a44_001",
        candidate_id="cand_rf_01_pa1",
        plan_id=rf_plan.plan_id,
        training_status=TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE,
        sandbox_status=ExecutionOutcomeStatus.SUCCEEDED,
        estimator_id="clf_random_forest",
        primary_metric_name="f1",
        primary_score=0.25,
        poor_performance=True,
    )
    res_b = orch.route_a4_revision(
        run_id="run_a44_001",
        correlation_id="corr_a44_001",
        outcome=poor_outcome,
        current_plan=rf_plan,
        planning_context=ctx,
        dataset_relative_path=rel_path,
        budget_mgr=budget_mgr,
        deadline=deadline,
        split_config=SplitConfig(n_splits=3),
    )
    assert res_b.proposal.decision == RevisionDecisionType.REPLACE
    assert res_b.proposal.routing_path == RevisionRoutingPath.PATH_B_NEW_STRATEGY
    assert len(res_b.executed_plans) >= 1
    assert all(p.model.estimator.component_id != "clf_random_forest" for p in res_b.executed_plans)
    assert len(res_b.training_results) >= 1

    # Third revision exceeds max_revisions=2 and is blocked by A1.
    with pytest.raises(AgentError) as exc:
        orch.route_a4_revision(
            run_id="run_a44_001",
            correlation_id="corr_a44_001",
            outcome=poor_outcome,
            current_plan=rf_plan,
            planning_context=ctx,
            dataset_relative_path=rel_path,
            budget_mgr=budget_mgr,
            deadline=deadline,
            split_config=SplitConfig(n_splits=3),
        )
    assert exc.value.error_info.code == AgentErrorCode.REPLAN_LIMIT_EXCEEDED.value
