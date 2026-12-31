"""Section 06 end-to-end integration tests: D1-D4 -> P1-P4 -> M1 -> M2 -> M4 -> M3 -> M5."""

from __future__ import annotations

import csv
import subprocess
import threading
from pathlib import Path

import numpy as np
import pandas as pd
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
    AssessmentController,
    AssessmentStage,
    ModelSelector,
    PartitionKind,
    ReliabilityAssessmentConfig,
    ReliabilityPolicyMode,
    SelectionOutcomeStatus,
    SelectionPolicy,
)
from agentic_automl.hpo import (
    HPOBudget,
    HPOStudyConfig,
    OptimizationController,
    SamplerKind,
)
from agentic_automl.pipelines import (
    ColumnGroupSpec,
    EstimatorSpec,
    ParameterSearchSpace,
    PipelineSpecification,
    PipelineTaskType,
    PreprocessingSpec,
    SearchSpaceKind,
    StepSpec,
    build_and_assemble_pipeline,
)
from agentic_automl.privacy import PrivacyController
from agentic_automl.reporting import ReportController, ReportStatus
from agentic_automl.sandbox import (
    CleanupStatus,
    DockerCliSandboxAdapter,
    EffectiveResourceLimits,
    RawContainerRun,
    SandboxManager,
    SandboxSettings,
)
from agentic_automl.sandbox.worker_entry import main as worker_main
from agentic_automl.training import (
    MetricDirection,
    PartitionLabel,
    SplitConfig,
    SplitManager,
    TrainingController,
    TrainingJobRequest,
    TrainingJobStatus,
    build_baseline_pipeline_spec,
)


class _OptionAM1InProcessAdapter:
    """Simulates Docker container transport while executing Option A worker_entry."""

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
            stdout="option_a_m1_ok",
            stderr="",
            duration_seconds=0.05,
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


def _write_clf_dataset(path: Path, n: int = 90) -> Path:
    rng = np.random.default_rng(42)
    tiers = ("basic", "plus", "pro")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tenure", "spend", "tier", "churn"])
        for i in range(n):
            tenure = int(rng.integers(1, 48))
            spend = float(round(20.0 + rng.uniform(0.0, 90.0), 2))
            tier = tiers[i % len(tiers)]
            churn = 1 if (spend > 65.0 and tenure < 24) or (i % 5 == 0) else 0
            w.writerow([tenure, spend, tier, churn])
    return path


def _write_reg_dataset(path: Path, n: int = 90) -> Path:
    rng = np.random.default_rng(99)
    materials = ("brick", "wood", "stone")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["area", "rooms", "material", "price"])
        for i in range(n):
            area = float(round(45.0 + rng.uniform(0.0, 140.0), 2))
            rooms = int(rng.integers(1, 6))
            mat = materials[i % len(materials)]
            price = round(50000.0 + area * 1200.0 + rooms * 8000.0 + rng.normal(0.0, 1500.0), 2)
            w.writerow([area, rooms, mat, price])
    return path


@pytest.mark.integration
def test_section06_full_classification_lifecycle_m1_to_m5(
    isolated_workspace: ManagedWorkspace,
    tmp_path: Path,
) -> None:
    csv_path = _write_clf_dataset(tmp_path / "sec06_clf.csv", n=90)
    dm = DatasetManager(isolated_workspace)
    ver = dm.ingest_local_path(csv_path).version_record
    assert ver is not None

    prof = DatasetProfiler().profile_dataset(
        dm, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="churn"
    )
    req = build_normalized_request(
        request_id="req_sec06_clf",
        version_record=ver,
        objective_original="Predict churn maximizing f1",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, prof)
    priv = PrivacyController(isolated_workspace, dm).assess_and_sanitize(
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        profile=prof,
    )

    sbx = SandboxManager(
        isolated_workspace, SandboxSettings(), adapter=_OptionAM1InProcessAdapter()
    )
    trainer = TrainingController(sbx)
    split_cfg = SplitConfig(n_splits=3, random_seed=42)

    # 1. Baseline via M1
    base_spec = build_baseline_pipeline_spec(
        prof, task, candidate_id="cand_base", run_id="run_s6_c"
    )
    base_env = trainer.execute_job(
        TrainingJobRequest(
            run_id="run_s6_c",
            experiment_id="exp_base",
            candidate_id="cand_base",
            correlation_id="corr_s6_c",
            spec=base_spec,
            dataset_reference=ver.to_f3_reference(),
            target_column="churn",
            task_type=PipelineTaskType.BINARY_CLASSIFICATION,
            primary_metric="f1",
            split_config=split_cfg,
            is_baseline=True,
        ),
        dataset_profile=prof,
        task_assessment=task,
        dataset_relative_path=ver.storage_locator,
    )
    assert base_env.training_result is not None
    assert base_env.training_result.status in {
        TrainingJobStatus.SUCCEEDED,
        TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE,
    }

    # 2. Bounded Optuna HPO on Random Forest via M2 -> M1
    rf_spec = PipelineSpecification(
        candidate_id="cand_rf",
        run_id="run_s6_c",
        dataset_reference=ver.to_f3_reference(),
        target_column="churn",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        columns=ColumnGroupSpec(
            numerical_columns=("tenure", "spend"),
            categorical_columns=("tier",),
        ),
        preprocessing=PreprocessingSpec(
            enabled=True,
            numerical_steps=(StepSpec(component_id="num_imputer_median"),),
            categorical_steps=(
                StepSpec(component_id="cat_imputer_most_frequent"),
                StepSpec(component_id="encoder_onehot", params={"sparse_output": False}),
            ),
        ),
        estimator=EstimatorSpec(component_id="clf_random_forest", params={"n_estimators": 20}),
    )
    hpo_summary = OptimizationController(trainer).optimize(
        HPOStudyConfig(
            study_name="rf_clf_study",
            run_id="run_s6_c",
            experiment_id="exp_hpo",
            correlation_id="corr_s6_c",
            base_spec=rf_spec,
            dataset_reference=ver.to_f3_reference(),
            primary_metric="f1",
            direction=MetricDirection.MAXIMIZE,
            split_config=split_cfg,
            sampler=SamplerKind.TPE,
            budget=HPOBudget(
                max_trials=3, total_timeout_seconds=60.0, per_trial_timeout_seconds=20.0
            ),
        ),
        dataset_profile=prof,
        task_assessment=task,
        dataset_relative_path=ver.storage_locator,
        search_space_overrides={
            "estimator.n_estimators": ParameterSearchSpace(
                kind=SearchSpaceKind.INT_UNIFORM, low=10, high=30, step=10
            ),
            "estimator.max_depth": ParameterSearchSpace(
                kind=SearchSpaceKind.INT_UNIFORM, low=2, high=6, step=2
            ),
        },
    )
    assert hpo_summary.best_pipeline_spec is not None
    assert hpo_summary.best_training_result is not None

    # 3. Pre-selection M4 reliability on permitted dev/val split (never touches final test)
    df = pd.read_csv(csv_path)
    split_bundle = SplitManager().plan_and_split(
        df,
        target_column="churn",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        dataset_reference=ver.to_f3_reference(),
        split_config=split_cfg,
    )
    tr_idx, va_idx = split_bundle.dev_folds()[0]
    feat_cols = ["tenure", "spend", "tier"]

    rel_ctrl = AssessmentController()
    pre_rels = []
    for cand_spec, cand_res in (
        (base_spec, base_env.training_result),
        (hpo_summary.best_pipeline_spec, hpo_summary.best_training_result),
    ):
        assembled_dev = build_and_assemble_pipeline(
            cand_spec, dataset_profile=prof, task_assessment=task
        )
        assert assembled_dev.pipeline is not None
        assembled_dev.pipeline.fit(df.iloc[tr_idx][feat_cols], df.iloc[tr_idx]["churn"])
        pre_rels.append(
            rel_ctrl.assess_pre_selection(
                run_id="run_s6_c",
                candidate_id=cand_spec.candidate_id,
                correlation_id="corr_s6_c",
                dataset_reference=ver.to_f3_reference(),
                pipeline_config_hash=cand_res.pipeline_config_hash,
                task_type=PipelineTaskType.BINARY_CLASSIFICATION,
                primary_metric="f1",
                numerical_columns=("tenure", "spend"),
                fitted_pipeline=assembled_dev.pipeline,
                X_val=df.iloc[va_idx][feat_cols],
                y_val=df.iloc[va_idx]["churn"],
            )
        )

    # 4. M3 Selection + sole M3->M1 Final-Test evaluation
    selector = ModelSelector()
    sel = selector.compare_and_select(
        run_id="run_s6_c",
        correlation_id="corr_s6_c",
        dataset_reference=ver.to_f3_reference(),
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        policy=SelectionPolicy(
            primary_metric="f1",
            direction=MetricDirection.MAXIMIZE,
            reliability_mode=ReliabilityPolicyMode.ADVISORY,
        ),
        training_results=[base_env.training_result],
        hpo_summaries=[hpo_summary],
        pre_selection_reliability=pre_rels,
    )
    assert sel.outcome_status in {
        SelectionOutcomeStatus.SELECTED,
        SelectionOutcomeStatus.SELECTED_WITH_TIE_BREAKER,
    }
    spec_map = {
        base_spec.candidate_id: base_spec,
        hpo_summary.best_pipeline_spec.candidate_id: hpo_summary.best_pipeline_spec,
    }
    assert sel.selected_candidate_id in spec_map
    winner_spec = spec_map[sel.selected_candidate_id]

    final_sel = selector.authorize_and_run_final_test(
        sel,
        selected_spec=winner_spec,
        training_controller=trainer,
        dataset_profile=prof,
        task_assessment=task,
        dataset_relative_path=ver.storage_locator,
        split_config=split_cfg,
    )
    assert final_sel.final_test_completed is True
    assert final_sel.final_test_result is not None
    assert final_sel.final_test_result.metric_identity is not None
    assert (
        final_sel.final_test_result.metric_identity.partition_label == PartitionLabel.FINAL_TEST
    )

    # 5. Post-selection M4 SHAP explanation on dev/val data (cannot reopen selection)
    winner_pipe = build_and_assemble_pipeline(
        winner_spec, dataset_profile=prof, task_assessment=task
    ).pipeline
    assert winner_pipe is not None
    winner_pipe.fit(df.iloc[tr_idx][feat_cols], df.iloc[tr_idx]["churn"])
    post_rel = rel_ctrl.explain_post_selection(
        run_id="run_s6_c",
        selected_candidate_id=winner_spec.candidate_id,
        selection_record_id=final_sel.selection_record_id,
        correlation_id="corr_s6_c",
        dataset_reference=ver.to_f3_reference(),
        pipeline_config_hash=final_sel.locked_config_hash or "",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        primary_metric="f1",
        numerical_columns=("tenure", "spend"),
        fitted_pipeline=winner_pipe,
        X_dev_train=df.iloc[tr_idx][feat_cols],
        X_val=df.iloc[va_idx][feat_cols],
        y_val=df.iloc[va_idx]["churn"],
        config=ReliabilityAssessmentConfig(
            stage=AssessmentStage.POST_SELECTION,
            partition_kind=PartitionKind.DEVELOPMENT_VALIDATION,
            selection_record_id=final_sel.selection_record_id,
            selected_candidate_id=winner_spec.candidate_id,
            run_shap=True,
        ),
    )
    assert post_rel.shap_explanations is not None
    assert post_rel.shap_explanations.applicable is True

    # 6. M5 Traceable HTML & JSON Report persisted to workspace
    rep_out = ReportController().generate_report(
        run_id="run_s6_c",
        correlation_id="corr_s6_c",
        dataset_profile=prof,
        task_assessment=task,
        privacy_decision=priv.to_f3_decision_reference(),
        pipeline_specs=[base_spec, winner_spec],
        training_results=[base_env.training_result],
        hpo_summaries=[hpo_summary],
        selection_record=final_sel,
        final_test_result=final_sel.final_test_result,
        reliability_results=[*pre_rels, post_rel],
        workspace=isolated_workspace,
    )
    assert rep_out.report.report_status in {
        ReportStatus.COMPLETE,
        ReportStatus.COMPLETE_WITH_WARNINGS,
    }
    assert rep_out.report.final_test_evaluated is True
    assert rep_out.report.consistency_check.passed is True
    assert "Untouched Final Test" in rep_out.html_content


@pytest.mark.integration
def test_section06_regression_lifecycle_m1_to_m5(
    isolated_workspace: ManagedWorkspace,
    tmp_path: Path,
) -> None:
    csv_path = _write_reg_dataset(tmp_path / "sec06_reg.csv", n=90)
    dm = DatasetManager(isolated_workspace)
    ver = dm.ingest_local_path(csv_path).version_record
    assert ver is not None
    prof = DatasetProfiler().profile_dataset(
        dm, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="price"
    )
    req = build_normalized_request(
        request_id="req_sec06_reg",
        version_record=ver,
        objective_original="Predict house price minimizing rmse",
        target_column="price",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.REGRESSION,
    )
    task = TaskAnalyzer().assess(req, prof)
    sbx = SandboxManager(
        isolated_workspace, SandboxSettings(), adapter=_OptionAM1InProcessAdapter()
    )
    trainer = TrainingController(sbx)
    split_cfg = SplitConfig(n_splits=3, random_seed=42)

    base_spec = build_baseline_pipeline_spec(
        prof, task, candidate_id="cand_reg_b", run_id="run_s6_r"
    )
    base_env = trainer.execute_job(
        TrainingJobRequest(
            run_id="run_s6_r",
            experiment_id="exp_reg_b",
            candidate_id="cand_reg_b",
            correlation_id="corr_s6_r",
            spec=base_spec,
            dataset_reference=ver.to_f3_reference(),
            target_column="price",
            task_type=PipelineTaskType.REGRESSION,
            primary_metric="rmse",
            split_config=split_cfg,
            is_baseline=True,
        ),
        dataset_profile=prof,
        task_assessment=task,
        dataset_relative_path=ver.storage_locator,
    )
    assert base_env.training_result is not None
    assert base_env.training_result.status == TrainingJobStatus.SUCCEEDED

    sel = ModelSelector().compare_and_select(
        run_id="run_s6_r",
        correlation_id="corr_s6_r",
        dataset_reference=ver.to_f3_reference(),
        task_type=PipelineTaskType.REGRESSION,
        policy=SelectionPolicy(primary_metric="rmse", direction=MetricDirection.MINIMIZE),
        training_results=[base_env.training_result],
    )
    final_sel = ModelSelector().authorize_and_run_final_test(
        sel,
        selected_spec=base_spec,
        training_controller=trainer,
        dataset_profile=prof,
        task_assessment=task,
        dataset_relative_path=ver.storage_locator,
        split_config=split_cfg,
    )
    assert final_sel.final_test_result is not None
    assert final_sel.final_test_result.status == TrainingJobStatus.SUCCEEDED

    rep_out = ReportController().generate_report(
        run_id="run_s6_r",
        correlation_id="corr_s6_r",
        dataset_profile=prof,
        task_assessment=task,
        training_results=[base_env.training_result],
        selection_record=final_sel,
        final_test_result=final_sel.final_test_result,
    )
    assert rep_out.report.final_test_evaluated is True
    assert rep_out.report.consistency_check.passed is True


@pytest.mark.docker
@pytest.mark.integration
def test_live_docker_m1_train_option_a_and_final_test(
    isolated_workspace: ManagedWorkspace,
    tmp_path: Path,
) -> None:
    """Opt-in live Docker test verifying M1 training & final test inside restricted container."""
    repo_root = Path(__file__).resolve().parents[2]
    build_proc = subprocess.run(
        [
            "docker",
            "build",
            "-f",
            str(repo_root / "docker" / "sandbox.Dockerfile"),
            "-t",
            "agentic-automl-sandbox:latest",
            str(repo_root),
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert build_proc.returncode == 0, build_proc.stderr

    csv_path = _write_clf_dataset(tmp_path / "docker_m1.csv", n=80)
    dm = DatasetManager(isolated_workspace)
    ver = dm.ingest_local_path(csv_path).version_record
    assert ver is not None
    prof = DatasetProfiler().profile_dataset(
        dm, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="churn"
    )
    req = build_normalized_request(
        request_id="req_docker_m1",
        version_record=ver,
        objective_original="Predict binary churn classification maximizing f1",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, prof)
    spec = build_baseline_pipeline_spec(prof, task, candidate_id="cand_dk_m1", run_id="run_dk_m1")

    settings = SandboxSettings()
    sbx = SandboxManager(isolated_workspace, settings, adapter=DockerCliSandboxAdapter(settings))
    trainer = TrainingController(sbx)

    dev_env = trainer.execute_job(
        TrainingJobRequest(
            run_id="run_dk_m1",
            experiment_id="exp_dk_m1",
            candidate_id="cand_dk_m1",
            correlation_id="corr_dk_m1",
            spec=spec,
            dataset_reference=ver.to_f3_reference(),
            target_column="churn",
            task_type=PipelineTaskType.BINARY_CLASSIFICATION,
            primary_metric="f1",
            split_config=SplitConfig(n_splits=3, random_seed=42),
            is_baseline=True,
        ),
        dataset_profile=prof,
        task_assessment=task,
        dataset_relative_path=ver.storage_locator,
    )
    assert dev_env.sandbox_result.cleanup_status == CleanupStatus.SUCCEEDED
    assert dev_env.sandbox_result.effective_limits is not None
    assert dev_env.sandbox_result.effective_limits.verified_by_runtime is True
    assert dev_env.training_result is not None
    assert dev_env.training_result.same_pipeline_object_verified is True

    sel = ModelSelector().compare_and_select(
        run_id="run_dk_m1",
        correlation_id="corr_dk_m1",
        dataset_reference=ver.to_f3_reference(),
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        policy=SelectionPolicy(primary_metric="f1", direction=MetricDirection.MAXIMIZE),
        training_results=[dev_env.training_result],
    )
    final_sel = ModelSelector().authorize_and_run_final_test(
        sel,
        selected_spec=spec,
        training_controller=trainer,
        dataset_profile=prof,
        task_assessment=task,
        dataset_relative_path=ver.storage_locator,
        split_config=SplitConfig(n_splits=3, random_seed=42),
    )
    assert final_sel.final_test_result is not None
    assert final_sel.final_test_result.status == TrainingJobStatus.SUCCEEDED
    assert final_sel.final_test_result.same_pipeline_object_verified is True
