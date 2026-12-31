"""Tests for M1.2 — Registered Candidate & Baseline Training Executor (XIV-91)."""

from __future__ import annotations

import csv
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.pipelines import (
    ColumnGroupSpec,
    EstimatorSpec,
    PipelineSpecification,
    PipelineTaskType,
    PreprocessingSpec,
    StepSpec,
    build_and_assemble_pipeline,
)
from agentic_automl.sandbox import (
    EffectiveResourceLimits,
    ExecutionOutcomeStatus,
    RawContainerRun,
    SandboxManager,
    SandboxSettings,
)
from agentic_automl.sandbox.worker_entry import main as worker_main
from agentic_automl.training import (
    SplitConfig,
    SplitStrategyKind,
    TrainingController,
    TrainingExecutor,
    TrainingJobRequest,
    TrainingJobStatus,
    build_baseline_pipeline_spec,
)


def _write_large_clf_csv(path: Path, n: int = 80) -> Path:
    rng = np.random.default_rng(7)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["num_a", "num_b", "cat_c", "target"])
        for i in range(n):
            a = float(rng.normal(0.0, 1.0) + (1.8 if i % 2 == 0 else -1.8))
            b = float(rng.normal(10.0, 2.0))
            cat = "tier_hi" if i % 2 == 0 else "tier_lo"
            y = 1 if i % 2 == 0 else 0
            w.writerow([round(a, 4), round(b, 4), cat, y])
    return path


class _InProcessM1Adapter:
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


def test_leakage_safe_preprocessing_fit_only_on_train_split(tmp_path: Path) -> None:
    """Verify scaler/imputer statistics come strictly from train rows, not val/test outliers."""
    # Construct dataset where test/val rows have extreme values on num_a.
    n = 60
    rows = []
    for i in range(n):
        rows.append(
            {
                "num_a": float(i % 5) if i < 40 else 10000.0,
                "cat_c": "x" if i % 2 == 0 else "y",
                "target": 1 if i % 2 == 0 else 0,
            }
        )
    df = pd.DataFrame(rows)

    from agentic_automl.contracts import DatasetReference
    from agentic_automl.data import (
        AccuracyLabel,
        AccuracyResultMetadata,
        ColumnSchemaInfo,
        ComplexityAssessment,
        ComplexityLevel,
        DecisionSource,
        DifficultyIndicator,
        DownstreamPlanningGuidance,
        DuplicateIntegritySummary,
        ExplorationScope,
        LogicalColumnType,
        MissingnessSummary,
        PlanningReadiness,
        ProfilingStatus,
        TargetSuitabilityReport,
        TargetSuitabilityStatus,
        TaskInterpretation,
        TaskType,
        TaskUnderstandingAssessment,
        UncertaintyAssessment,
        UncertaintyLevel,
    )
    from agentic_automl.data.profile_schemas import DatasetProfile

    ds = DatasetReference(
        dataset_id="ds_leak",
        dataset_version="v1",
        fingerprint_sha256="c" * 64,
        row_count=n,
        column_count=3,
    )
    exact = AccuracyResultMetadata(label=AccuracyLabel.EXACT, method="full")
    prof = DatasetProfile(
        profile_id="prof_leak",
        dataset_reference=ds,
        confirmed_target_column="target",
        row_count=n,
        column_count=3,
        memory_footprint_bytes=100,
        profiler_version="d2-1.0",
        status=ProfilingStatus.COMPLETE,
        schema_accuracy=exact,
        distributions_accuracy=exact,
        target_accuracy=exact,
        columns=(
            ColumnSchemaInfo(
                column_name="num_a",
                position=0,
                physical_dtype="float64",
                logical_type=LogicalColumnType.FLOAT,
                type_evidence="float",
                non_missing_count=n,
                missing_count=0,
                unique_count=6,
                cardinality_ratio=0.1,
                accuracy=exact,
            ),
            ColumnSchemaInfo(
                column_name="cat_c",
                position=1,
                physical_dtype="object",
                logical_type=LogicalColumnType.CATEGORICAL,
                type_evidence="cat",
                non_missing_count=n,
                missing_count=0,
                unique_count=2,
                cardinality_ratio=0.05,
                accuracy=exact,
            ),
            ColumnSchemaInfo(
                column_name="target",
                position=2,
                physical_dtype="int64",
                logical_type=LogicalColumnType.INTEGER,
                type_evidence="int",
                non_missing_count=n,
                missing_count=0,
                unique_count=2,
                cardinality_ratio=0.05,
                accuracy=exact,
            ),
        ),
        missingness=MissingnessSummary(
            total_cells=n * 3,
            total_missing_cells=0,
            overall_missing_pct=0.0,
            rows_with_any_missing=0,
            rows_with_any_missing_pct=0.0,
            accuracy=exact,
        ),
        duplicates=DuplicateIntegritySummary(
            duplicate_rows_accuracy=exact, redundant_features_accuracy=exact
        ),
    )
    task = TaskUnderstandingAssessment(
        assessment_id="task_leak",
        request_id="req_leak",
        dataset_reference=ds,
        profile_id="prof_leak",
        rule_version="d3-1.0",
        task_interpretation=TaskInterpretation(
            objective_original="Predict target",
            task_type=TaskType.BINARY_CLASSIFICATION,
            requested_hint="classification",
            source=DecisionSource.SYSTEM_DETECTED,
            evidence=("binary",),
        ),
        target_suitability=TargetSuitabilityReport(
            target_column="target",
            status=TargetSuitabilityStatus.SUITABLE,
            target_accuracy_label=AccuracyLabel.EXACT,
            evidence=("ok",),
        ),
        complexity=ComplexityAssessment(
            level=ComplexityLevel.LOW,
            rule_version="1.0",
            indicators=(
                DifficultyIndicator(
                    indicator_name="size", level=ComplexityLevel.LOW, evidence="small", source="D3"
                ),
            ),
            contributing_rules=("small",),
        ),
        uncertainty=UncertaintyAssessment(level=UncertaintyLevel.LOW, reasons=("exact",)),
        planning_readiness=PlanningReadiness.READY,
        is_planning_ready=True,
        planning_guidance=DownstreamPlanningGuidance(
            task_type=TaskType.BINARY_CLASSIFICATION,
            confirmed_target_column="target",
            exploration_scope=ExplorationScope.BALANCED,
            complexity_level=ComplexityLevel.LOW,
            uncertainty_level=UncertaintyLevel.LOW,
        ),
    )
    spec = PipelineSpecification(
        candidate_id="cand_leak",
        run_id="run_leak",
        dataset_reference=ds,
        target_column="target",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        columns=ColumnGroupSpec(numerical_columns=("num_a",), categorical_columns=("cat_c",)),
        preprocessing=PreprocessingSpec(
            enabled=True,
            numerical_steps=(StepSpec(component_id="scaler_standard"),),
            categorical_steps=(
                StepSpec(component_id="encoder_onehot", params={"sparse_output": False}),
            ),
        ),
        estimator=EstimatorSpec(component_id="clf_logistic_regression"),
    )
    assembled = build_and_assemble_pipeline(spec, dataset_profile=prof, task_assessment=task)
    job = TrainingJobRequest(
        run_id="run_leak",
        experiment_id="exp_leak",
        candidate_id="cand_leak",
        correlation_id="corr_leak",
        spec=spec,
        dataset_reference=ds,
        target_column="target",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        primary_metric="f1",
        split_config=SplitConfig(strategy=SplitStrategyKind.HOLDOUT, test_size=0.2, val_size=0.2),
    )
    res, _ = TrainingExecutor().execute_development(
        job, assembled=assembled, df=df, dataset_profile=prof, task_assessment=task
    )
    assert res.status in {TrainingJobStatus.SUCCEEDED, TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE}
    assert res.same_pipeline_object_verified is True
    # Check fitted scaler mean on live pipeline matches only train rows, not full dataset mean.
    prep_ct = assembled.pipeline.named_steps["preprocessor"]
    scaler = prep_ct.named_transformers_["numerical"].steps[0][1]
    full_mean = float(df["num_a"].mean())
    assert abs(float(scaler.mean_[0]) - full_mean) > 10.0


def test_training_controller_dispatches_baseline_and_candidate_via_p4_option_a(
    isolated_workspace: ManagedWorkspace,
    tmp_path: Path,
) -> None:
    csv_path = _write_large_clf_csv(tmp_path / "clf80.csv", n=80)
    dm = DatasetManager(isolated_workspace)
    ver = dm.ingest_local_path(csv_path).version_record
    assert ver is not None
    prof = DatasetProfiler().profile_dataset(
        dm, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="target"
    )
    req = build_normalized_request(
        request_id="req_m1_2",
        version_record=ver,
        objective_original="Predict target maximizing f1",
        target_column="target",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, prof)

    baseline_spec = build_baseline_pipeline_spec(
        prof, task, candidate_id="cand_base", run_id="run_m1_2"
    )
    sbx = SandboxManager(isolated_workspace, SandboxSettings(), adapter=_InProcessM1Adapter())
    ctrl = TrainingController(sbx)
    job = TrainingJobRequest(
        run_id="run_m1_2",
        experiment_id="exp_m1_2",
        candidate_id="cand_base",
        correlation_id="corr_m1_2",
        spec=baseline_spec,
        dataset_reference=ver.to_f3_reference(),
        target_column="target",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        primary_metric="f1",
        is_baseline=True,
    )
    env = ctrl.execute_job(
        job,
        dataset_profile=prof,
        task_assessment=task,
        dataset_relative_path=ver.storage_locator,
    )
    assert env.sandbox_result.status == ExecutionOutcomeStatus.SUCCEEDED
    assert env.training_result is not None
    assert env.training_result.status == TrainingJobStatus.SUCCEEDED
    assert env.training_result.is_baseline is True
    assert env.training_result.same_pipeline_object_verified is True
    assert env.training_result.validation_metrics is not None
    assert env.training_result.validation_metrics.primary_score >= 0.8
    assert env.events and env.events[0].event_type == "m1.training.completed"


def test_training_controller_fails_closed_without_unsandboxed_fallback(
    isolated_workspace: ManagedWorkspace,
    tmp_path: Path,
) -> None:
    """When sandbox image is unavailable, M1 must fail cleanly with NO unsandboxed training."""
    csv_path = _write_large_clf_csv(tmp_path / "clf_fail.csv", n=40)
    dm = DatasetManager(isolated_workspace)
    ver = dm.ingest_local_path(csv_path).version_record
    assert ver is not None
    prof = DatasetProfiler().profile_dataset(
        dm, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="target"
    )
    req = build_normalized_request(
        request_id="req_m1_fail",
        version_record=ver,
        objective_original="Predict target",
        target_column="target",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, prof)
    spec = build_baseline_pipeline_spec(prof, task, candidate_id="cand_nosbx", run_id="run_nosbx")

    class _UnavailableDockerAdapter:
        def check_image_available(self, image: str) -> tuple[bool, str | None]:
            return False, "No local sandbox image"

        def cleanup_container(self, container_name: str) -> tuple[bool, str | None]:
            return True, None

        def run_container(self, **kwargs: object) -> RawContainerRun:
            raise AssertionError("Must not invoke run_container when image is unavailable")

    sbx = SandboxManager(isolated_workspace, SandboxSettings(), adapter=_UnavailableDockerAdapter())
    ctrl = TrainingController(sbx)
    job = TrainingJobRequest(
        run_id="run_nosbx",
        experiment_id="exp_nosbx",
        candidate_id="cand_nosbx",
        correlation_id="corr_nosbx",
        spec=spec,
        dataset_reference=ver.to_f3_reference(),
        target_column="target",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        primary_metric="f1",
    )
    env = ctrl.execute_job(
        job,
        dataset_profile=prof,
        task_assessment=task,
        dataset_relative_path=ver.storage_locator,
    )
    assert env.sandbox_result.status == ExecutionOutcomeStatus.INFRASTRUCTURE_FAILED
    assert env.training_result is not None
    assert env.training_result.status == TrainingJobStatus.FIT_FAILED
    assert env.training_result.same_pipeline_object_verified is False
