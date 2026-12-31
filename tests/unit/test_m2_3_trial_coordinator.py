"""Tests for M2.3 — Trial Coordination, Budgets & Optional Pruning (XIV-97)."""

from __future__ import annotations

import csv
import threading
from pathlib import Path

import numpy as np
import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import BudgetReference
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.hpo import (
    HPOBudget,
    HPOStudyConfig,
    OptimizationController,
    PrunerKind,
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
)
from agentic_automl.sandbox import (
    EffectiveResourceLimits,
    RawContainerRun,
    SandboxManager,
    SandboxSettings,
)
from agentic_automl.sandbox.worker_entry import main as worker_main
from agentic_automl.training import (
    EvaluationScope,
    MetricDirection,
    SplitConfig,
    TrainingController,
)


class _InProcessM2Adapter:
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


def test_hpo_coordinator_respects_budget_clamping_and_final_test_exclusion(
    isolated_workspace: ManagedWorkspace,
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "hpo_clf.csv"
    rng = np.random.default_rng(19)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x1", "x2", "target"])
        for i in range(60):
            x1 = float(rng.normal(1.5 if i % 2 == 0 else -1.5, 0.8))
            x2 = float(rng.normal(0.0, 1.0))
            w.writerow([round(x1, 4), round(x2, 4), i % 2])

    dm = DatasetManager(isolated_workspace)
    ver = dm.ingest_local_path(csv_path).version_record
    assert ver is not None
    prof = DatasetProfiler().profile_dataset(
        dm, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="target"
    )
    req = build_normalized_request(
        request_id="req_m2_3",
        version_record=ver,
        objective_original="Predict target maximizing f1",
        target_column="target",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, prof)
    spec = PipelineSpecification(
        candidate_id="cand_dt",
        run_id="run_m2_3",
        dataset_reference=ver.to_f3_reference(),
        target_column="target",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        columns=ColumnGroupSpec(numerical_columns=("x1", "x2")),
        preprocessing=PreprocessingSpec(
            enabled=True, numerical_steps=(StepSpec(component_id="num_imputer_median"),)
        ),
        estimator=EstimatorSpec(component_id="clf_decision_tree"),
    )

    # Cannot construct HPOStudyConfig with FINAL_TEST scope.
    with pytest.raises(ValueError, match="DEVELOPMENT_VALIDATION"):
        HPOStudyConfig(
            study_name="bad_ft",
            run_id="run_m2_3",
            experiment_id="exp_m2_3",
            correlation_id="corr_m2_3",
            base_spec=spec,
            dataset_reference=ver.to_f3_reference(),
            primary_metric="f1",
            direction=MetricDirection.MAXIMIZE,
            evaluation_scope=EvaluationScope.FINAL_TEST,
        )

    sbx = SandboxManager(isolated_workspace, SandboxSettings(), adapter=_InProcessM2Adapter())
    opt = OptimizationController(TrainingController(sbx))
    cfg = HPOStudyConfig(
        study_name="dt_study",
        run_id="run_m2_3",
        experiment_id="exp_m2_3",
        correlation_id="corr_m2_3",
        base_spec=spec,
        dataset_reference=ver.to_f3_reference(),
        primary_metric="f1",
        direction=MetricDirection.MAXIMIZE,
        split_config=SplitConfig(n_splits=3),
        sampler=SamplerKind.TPE,
        pruner=PrunerKind.MEDIAN,
        budget=HPOBudget(max_trials=10, total_timeout_seconds=60.0, per_trial_timeout_seconds=20.0),
        budget_reference=BudgetReference(budget_id="b1", max_trials=3, timeout_seconds=60.0),
    )
    summary = opt.optimize(
        cfg,
        dataset_profile=prof,
        task_assessment=task,
        dataset_relative_path=ver.storage_locator,
        search_space_overrides={
            "estimator.max_depth": ParameterSearchSpace(
                kind=SearchSpaceKind.INT_UNIFORM, low=2, high=6, step=1
            )
        },
    )
    # Clamped by BudgetReference max_trials=3.
    assert summary.total_trials_run == 3
    assert summary.pruning_applied is True
    assert summary.best_trial_number is not None
    assert summary.best_objective_value is not None
    assert summary.best_pipeline_spec is not None
    assert summary.best_training_result is not None
