"""Tests for M2.4 — Trial Outcomes, Duplicate Invalid Guard & Resilience (XIV-98)."""

from __future__ import annotations

import csv
import threading
from pathlib import Path

import numpy as np

from agentic_automl.config import ManagedWorkspace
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
    SamplerKind,
    TrialOutcomeStatus,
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
from agentic_automl.training import MetricDirection, SplitConfig, TrainingController


class _SecondTrialFailsAdapter:
    def __init__(self) -> None:
        self.calls = 0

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
        self.calls += 1
        if self.calls == 2:
            return RawContainerRun(
                exit_code=None,
                stdout="",
                stderr="",
                duration_seconds=0.5,
                timed_out=True,
            )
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


def test_completed_trials_survive_timeout_and_duplicate_invalid_config_not_retried(
    isolated_workspace: ManagedWorkspace,
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "m2_4.csv"
    rng = np.random.default_rng(5)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x1", "x2", "target"])
        for i in range(50):
            w.writerow([round(float(rng.normal()), 4), round(float(rng.normal()), 4), i % 2])

    dm = DatasetManager(isolated_workspace)
    ver = dm.ingest_local_path(csv_path).version_record
    assert ver is not None
    prof = DatasetProfiler().profile_dataset(
        dm, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="target"
    )
    req = build_normalized_request(
        request_id="req_m2_4",
        version_record=ver,
        objective_original="Predict target",
        target_column="target",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, prof)
    spec = PipelineSpecification(
        candidate_id="cand_dt4",
        run_id="run_m2_4",
        dataset_reference=ver.to_f3_reference(),
        target_column="target",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        columns=ColumnGroupSpec(numerical_columns=("x1", "x2")),
        preprocessing=PreprocessingSpec(
            enabled=True, numerical_steps=(StepSpec(component_id="num_imputer_median"),)
        ),
        estimator=EstimatorSpec(component_id="clf_decision_tree"),
    )

    adapter = _SecondTrialFailsAdapter()
    sbx = SandboxManager(isolated_workspace, SandboxSettings(), adapter=adapter)
    opt = OptimizationController(TrainingController(sbx))
    cfg = HPOStudyConfig(
        study_name="resilience_study",
        run_id="run_m2_4",
        experiment_id="exp_m2_4",
        correlation_id="corr_m2_4",
        base_spec=spec,
        dataset_reference=ver.to_f3_reference(),
        primary_metric="f1",
        direction=MetricDirection.MAXIMIZE,
        split_config=SplitConfig(n_splits=3),
        sampler=SamplerKind.RANDOM,
        budget=HPOBudget(max_trials=3, total_timeout_seconds=60.0, per_trial_timeout_seconds=20.0),
    )
    summary = opt.optimize(
        cfg,
        dataset_profile=prof,
        task_assessment=task,
        dataset_relative_path=ver.storage_locator,
    )
    assert summary.total_trials_run == 3
    assert summary.timed_out_count == 1
    assert summary.completed_count + summary.poor_performance_count == 2
    assert summary.best_trial_number is not None
    assert len(summary.events) == 3

    # Duplicate invalid config test: logistic regression with invalid l1_ratio=0.5 & solver='lbfgs'.
    bad_logreg = spec.model_copy(
        update={
            "candidate_id": "cand_bad_lr",
            "estimator": EstimatorSpec(
                component_id="clf_logistic_regression",
                params={"solver": "lbfgs", "l1_ratio": 0.5},
            ),
        }
    )
    adapter2 = _SecondTrialFailsAdapter()
    opt2 = OptimizationController(
        TrainingController(SandboxManager(isolated_workspace, SandboxSettings(), adapter=adapter2))
    )
    cfg2 = cfg.model_copy(update={"study_name": "invalid_study", "base_spec": bad_logreg})
    summary2 = opt2.optimize(
        cfg2,
        dataset_profile=prof,
        task_assessment=task,
        dataset_relative_path=ver.storage_locator,
        search_space_overrides={
            "estimator.C": ParameterSearchSpace(
                kind=SearchSpaceKind.FLOAT_LOG_UNIFORM, low=0.1, high=10.0
            )
        },
    )
    assert summary2.invalid_config_count == 3
    assert adapter2.calls == 0  # Rejected deterministically before invoking M1/sandbox!
    assert summary2.a4_feedback is not None
    assert summary2.a4_feedback.correctable is True
    assert all(t.status == TrialOutcomeStatus.INVALID_CONFIG for t in summary2.trials)
