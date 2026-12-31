"""Tests for M1.4 — Result Provenance, Failure Handling & M3 Final-Test Auth (XIV-93)."""

from __future__ import annotations

import csv
import threading
from pathlib import Path

import numpy as np

from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import deserialize_contract_json, serialize_contract_json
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
    FinalTestAuthorizationToken,
    PartitionLabel,
    TrainingController,
    TrainingJobRequest,
    TrainingJobStatus,
    TrainingResult,
    build_baseline_pipeline_spec,
    compute_authorization_signature,
)


def _write_reg_csv(path: Path, n: int = 60) -> Path:
    rng = np.random.default_rng(11)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x1", "x2", "target"])
        for _ in range(n):
            x1 = float(rng.normal(0.0, 2.0))
            x2 = float(rng.normal(5.0, 1.0))
            y = 3.0 * x1 - 0.5 * x2 + float(rng.normal(0.0, 0.2))
            w.writerow([round(x1, 4), round(x2, 4), round(y, 4)])
    return path


class _TimeoutThenSuccessAdapter:
    def __init__(self, timeout_cand_id: str) -> None:
        self._timeout_cand_id = timeout_cand_id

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
        if request.candidate_id == self._timeout_cand_id:
            return RawContainerRun(
                exit_code=None,
                stdout="",
                stderr="",
                duration_seconds=1.0,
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


def test_batch_preserves_completed_candidate_when_sibling_times_out_and_json_roundtrip(
    isolated_workspace: ManagedWorkspace,
    tmp_path: Path,
) -> None:
    csv_path = _write_reg_csv(tmp_path / "reg60.csv", n=60)
    dm = DatasetManager(isolated_workspace)
    ver = dm.ingest_local_path(csv_path).version_record
    assert ver is not None
    prof = DatasetProfiler().profile_dataset(
        dm, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="target"
    )
    req = build_normalized_request(
        request_id="req_m1_4",
        version_record=ver,
        objective_original="Predict continuous target minimizing rmse",
        target_column="target",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.REGRESSION,
    )
    task = TaskAnalyzer().assess(req, prof)

    base_spec = build_baseline_pipeline_spec(prof, task, candidate_id="cand_ok", run_id="run_m1_4")
    rf_spec = PipelineSpecification(
        candidate_id="cand_timeout",
        run_id="run_m1_4",
        dataset_reference=ver.to_f3_reference(),
        target_column="target",
        task_type=PipelineTaskType.REGRESSION,
        columns=ColumnGroupSpec(numerical_columns=("x1", "x2")),
        preprocessing=PreprocessingSpec(
            enabled=True,
            numerical_steps=(StepSpec(component_id="num_imputer_median"),),
        ),
        estimator=EstimatorSpec(component_id="reg_random_forest", params={"n_estimators": 20}),
    )

    sbx = SandboxManager(
        isolated_workspace, SandboxSettings(), adapter=_TimeoutThenSuccessAdapter("cand_timeout")
    )
    ctrl = TrainingController(sbx)
    jobs = [
        TrainingJobRequest(
            run_id="run_m1_4",
            experiment_id="exp_1",
            candidate_id="cand_ok",
            correlation_id="corr_m1_4",
            spec=base_spec,
            dataset_reference=ver.to_f3_reference(),
            target_column="target",
            task_type=PipelineTaskType.REGRESSION,
            primary_metric="rmse",
            is_baseline=True,
        ),
        TrainingJobRequest(
            run_id="run_m1_4",
            experiment_id="exp_2",
            candidate_id="cand_timeout",
            correlation_id="corr_m1_4",
            spec=rf_spec,
            dataset_reference=ver.to_f3_reference(),
            target_column="target",
            task_type=PipelineTaskType.REGRESSION,
            primary_metric="rmse",
        ),
    ]
    batch = ctrl.train_batch(
        jobs,
        dataset_profile=prof,
        task_assessment=task,
        dataset_relative_path=ver.storage_locator,
    )
    assert len(batch.completed_results) == 1
    assert len(batch.failed_results) == 1
    assert batch.completed_results[0].candidate_id == "cand_ok"
    assert batch.failed_results[0].status == TrainingJobStatus.TIMEOUT
    assert batch.envelopes[1].a4_feedback is not None
    assert batch.envelopes[1].a4_feedback.correctable is True

    # JSON round-trip via F3 contract helper.
    restored = deserialize_contract_json(
        TrainingResult,
        serialize_contract_json(batch.completed_results[0]),
        expected_schema_name="m1.training_result",
    )
    assert restored.pipeline_config_hash == batch.completed_results[0].pipeline_config_hash


def test_m3_authorized_final_test_evaluation_and_forged_auth_rejection(
    isolated_workspace: ManagedWorkspace,
    tmp_path: Path,
) -> None:
    csv_path = _write_reg_csv(tmp_path / "reg_ft.csv", n=60)
    dm = DatasetManager(isolated_workspace)
    ver = dm.ingest_local_path(csv_path).version_record
    assert ver is not None
    prof = DatasetProfiler().profile_dataset(
        dm, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="target"
    )
    req = build_normalized_request(
        request_id="req_m1_ft",
        version_record=ver,
        objective_original="Predict continuous target minimizing rmse",
        target_column="target",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.REGRESSION,
    )
    task = TaskAnalyzer().assess(req, prof)
    spec = build_baseline_pipeline_spec(prof, task, candidate_id="cand_ft", run_id="run_m1_ft")

    sbx = SandboxManager(
        isolated_workspace, SandboxSettings(), adapter=_TimeoutThenSuccessAdapter("none")
    )
    ctrl = TrainingController(sbx)

    dev_job = TrainingJobRequest(
        run_id="run_m1_ft",
        experiment_id="exp_ft",
        candidate_id="cand_ft",
        correlation_id="corr_ft",
        spec=spec,
        dataset_reference=ver.to_f3_reference(),
        target_column="target",
        task_type=PipelineTaskType.REGRESSION,
        primary_metric="rmse",
    )
    dev_env = ctrl.execute_job(
        dev_job,
        dataset_profile=prof,
        task_assessment=task,
        dataset_relative_path=ver.storage_locator,
    )
    assert dev_env.training_result is not None
    assert dev_env.training_result.split_manifest is not None

    # Final-test requires valid M3 signature.
    forged_auth = FinalTestAuthorizationToken(
        authorization_id="auth_bad",
        run_id="run_m1_ft",
        selection_record_id="sel_ft",
        candidate_id="cand_ft",
        dataset_id=ver.dataset_id,
        dataset_version=ver.version_id,
        dataset_fingerprint_sha256=ver.content_hash,
        pipeline_config_hash=dev_env.training_result.pipeline_config_hash,
        split_id=dev_env.training_result.split_manifest.split_id,
        signature_sha256="0" * 64,
    )

    bad_ft_job = TrainingJobRequest(
        run_id="run_m1_ft",
        experiment_id="exp_ft",
        candidate_id="cand_ft",
        correlation_id="corr_ft",
        spec=spec,
        dataset_reference=ver.to_f3_reference(),
        target_column="target",
        task_type=PipelineTaskType.REGRESSION,
        primary_metric="rmse",
        evaluation_scope=EvaluationScope.FINAL_TEST,
        final_test_authorization=forged_auth,
    )
    bad_ft_env = ctrl.execute_job(
        bad_ft_job,
        dataset_profile=prof,
        task_assessment=task,
        dataset_relative_path=ver.storage_locator,
    )
    assert bad_ft_env.final_test_result is not None
    assert bad_ft_env.final_test_result.status == TrainingJobStatus.FINAL_TEST_UNAUTHORIZED

    sig = compute_authorization_signature(
        authorization_id="auth_good",
        run_id="run_m1_ft",
        selection_record_id="sel_ft",
        candidate_id="cand_ft",
        dataset_id=ver.dataset_id,
        dataset_version=ver.version_id,
        dataset_fingerprint_sha256=ver.content_hash,
        pipeline_config_hash=dev_env.training_result.pipeline_config_hash,
        split_id=dev_env.training_result.split_manifest.split_id,
        issued_by="M3",
    )
    good_auth = forged_auth.model_copy(
        update={"authorization_id": "auth_good", "signature_sha256": sig}
    )
    good_ft_job = bad_ft_job.model_copy(update={"final_test_authorization": good_auth})
    good_ft_env = ctrl.execute_job(
        good_ft_job,
        dataset_profile=prof,
        task_assessment=task,
        dataset_relative_path=ver.storage_locator,
    )
    assert good_ft_env.final_test_result is not None
    assert good_ft_env.final_test_result.status == TrainingJobStatus.SUCCEEDED
    assert good_ft_env.final_test_result.metric_identity is not None
    assert (
        good_ft_env.final_test_result.metric_identity.partition_label
        == PartitionLabel.FINAL_TEST
    )
    assert good_ft_env.final_test_result.test_metrics is not None
    assert good_ft_env.final_test_result.test_metrics.primary_score is not None
