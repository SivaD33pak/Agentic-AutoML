"""Tests for S3.4 — Verified Export, Authoritative S3 Status & Lifecycle (XIV-143)."""

from __future__ import annotations

import io
import zipfile

import pandas as pd
import pytest

from agentic_automl.artifacts import (
    ArtifactError,
    ArtifactErrorCode,
    ArtifactLifecycleState,
    ArtifactManager,
    issue_packaging_authorization,
)
from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.evaluation import ModelSelector, SelectionPolicy
from agentic_automl.memory import (
    ArtifactAvailabilityState,
    ExperimentRepository,
    ExperimentRunRecord,
    SafeDatasetDescriptor,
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
from agentic_automl.training import (
    MetricDirection,
    MetricIdentity,
    MetricScoreSet,
    PartitionLabel,
    SplitStrategyKind,
    TrainingDiagnostics,
    TrainingJobStatus,
    TrainingResult,
)


def _setup_fitted_fixture(workspace: ManagedWorkspace):
    dm = DatasetManager(workspace)
    csv_bytes = "\n".join(
        [
            "num1,cat1,target",
            *[
                f"{float(i % 7) + 1.0},{'a' if i % 2 == 0 else 'b'},{1 if i % 3 == 0 else 0}"
                for i in range(30)
            ],
        ]
    ).encode("utf-8")
    intake = dm.ingest_bytes(csv_bytes, filename="s34.csv", dataset_name="s34_ds")
    ver = intake.version_record
    assert ver is not None
    profile = DatasetProfiler().profile_dataset(
        dm, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="target"
    )
    req = build_normalized_request(
        request_id="req_s31_001",
        version_record=ver,
        objective_original="Classify binary target accurately",
        target_column="target",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, profile)
    spec = PipelineSpecification(
        candidate_id="cand_s31_win",
        run_id="run_s31_001",
        task_id="task_s31_001",
        dataset_reference=ver.to_f3_reference(),
        target_column="target",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        columns=ColumnGroupSpec(numerical_columns=("num1",), categorical_columns=("cat1",)),
        preprocessing=PreprocessingSpec(
            enabled=True,
            numerical_steps=(StepSpec(component_id="num_imputer_median"),),
            categorical_steps=(
                StepSpec(component_id="cat_imputer_most_frequent"),
                StepSpec(component_id="encoder_onehot"),
            ),
        ),
        estimator=EstimatorSpec(component_id="clf_logistic_regression"),
    )
    assembled = build_and_assemble_pipeline(
        spec, dataset_profile=profile, task_assessment=task
    )
    assert assembled.pipeline is not None
    full_hash = assembled.result.full_config_hash
    assert full_hash is not None
    df = pd.read_csv(dm.resolve_version_file(ver.dataset_id, ver.version_id))
    fitted = assembled.pipeline.fit(df[["num1", "cat1"]], df["target"])
    tr = TrainingResult(
        run_id="run_s31_001",
        experiment_id="exp_s31_001",
        candidate_id="cand_s31_win",
        correlation_id="corr_s31_001",
        status=TrainingJobStatus.SUCCEEDED,
        dataset_reference=ver.to_f3_reference(),
        target_column="target",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        pipeline_spec_version=spec.spec_version,
        registry_version=spec.registry_version,
        pipeline_config_hash=full_hash,
        estimator_id="clf_logistic_regression",
        metric_identity=MetricIdentity(
            metric_name="f1",
            direction=MetricDirection.MAXIMIZE,
            task_type=PipelineTaskType.BINARY_CLASSIFICATION,
            validation_protocol=SplitStrategyKind.STRATIFIED_HOLDOUT,
            split_id="c" * 64,
            dataset_version=ver.version_id,
            pipeline_config_hash=full_hash,
            partition_label=PartitionLabel.VALIDATION,
        ),
        train_metrics=MetricScoreSet(
            primary_metric_name="f1", primary_score=0.90, metrics={"f1": 0.90}
        ),
        validation_metrics=MetricScoreSet(
            primary_metric_name="f1", primary_score=0.85, metrics={"f1": 0.85}
        ),
        diagnostics=TrainingDiagnostics(),
        random_seed=42,
        same_pipeline_object_verified=True,
        duration_seconds=0.1,
    )
    sel = ModelSelector().compare_and_select(
        run_id="run_s31_001",
        correlation_id="corr_s31_001",
        dataset_reference=ver.to_f3_reference(),
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        policy=SelectionPolicy(primary_metric="f1", direction=MetricDirection.MAXIMIZE),
        training_results=[tr],
    )
    auth = issue_packaging_authorization(
        run_id="run_s31_001",
        selection_record_id=sel.selection_record_id,
        candidate_id="cand_s31_win",
        experiment_id="exp_s31_001",
        dataset_reference=ver.to_f3_reference(),
        pipeline_config_hash=full_hash,
    )
    return profile, task, spec, assembled, fitted, sel, auth, full_hash


@pytest.mark.unit
def test_s3_4_verified_export_and_corrupt_artifact_rejection(
    isolated_workspace: ManagedWorkspace,
) -> None:
    profile, _, spec, _, fitted, sel, auth, full_hash = _setup_fitted_fixture(isolated_workspace)
    mgr = ArtifactManager(isolated_workspace)
    summary, _, _, _ = mgr.package_and_verify(
        pipeline=fitted,
        spec=spec,
        selection_record=sel,
        authorization=auth,
        run_id="run_s31_001",
        experiment_id="exp_s31_001",
        correlation_id="corr_s31_001",
        pipeline_config_hash=full_hash,
        dataset_profile=profile,
    )

    bundle = mgr.export_verified_package(summary.artifact_id)
    assert bundle.filename.endswith(".zip")
    with zipfile.ZipFile(io.BytesIO(bundle.zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert names == {
            "model_pipeline.joblib",
            "manifest.json",
            "requirements.txt",
            "verification.json",
        }
        manifest_txt = zf.read("manifest.json").decode("utf-8")
        assert str(isolated_workspace.root) not in manifest_txt

    # Corrupt stored pipeline byte -> S3 refuses export
    paths = mgr.store.resolve_trusted_unit_paths(summary.artifact_id)
    raw = bytearray(paths.pipeline_path.read_bytes())
    raw[-1] ^= 0x01
    paths.pipeline_path.write_bytes(bytes(raw))

    with pytest.raises(ArtifactError) as exc_exp:
        mgr.export_verified_package(summary.artifact_id)
    assert exc_exp.value.error_info.code == ArtifactErrorCode.EXPORT_FORBIDDEN.value


@pytest.mark.unit
def test_s3_4_authoritative_over_stale_e1_snapshot(
    isolated_workspace: ManagedWorkspace,
) -> None:
    profile, _, spec, _, fitted, sel, auth, full_hash = _setup_fitted_fixture(isolated_workspace)
    repo = ExperimentRepository(isolated_workspace)
    try:
        repo.create_run(
            ExperimentRunRecord(
                run_id="run_s31_001",
                correlation_id="corr_s31_001",
                request_id="req_s31_001",
                task_type="binary_classification",
                objective_sanitized="Classify target",
                lifecycle_status="COMPLETED",
                dataset_descriptor=SafeDatasetDescriptor.from_dataset_profile(profile),
            )
        )
        mgr = ArtifactManager(isolated_workspace)
        summary, _, _, _ = mgr.package_and_verify(
            pipeline=fitted,
            spec=spec,
            selection_record=sel,
            authorization=auth,
            run_id="run_s31_001",
            experiment_id="exp_s31_001",
            correlation_id="corr_s31_001",
            pipeline_config_hash=full_hash,
            dataset_profile=profile,
            experiment_repository=repo,
        )
        assert summary.verified is True

        # Delete binary on disk while E1 still holds stale AVAILABLE snapshot
        paths = mgr.store.resolve_trusted_unit_paths(summary.artifact_id)
        paths.pipeline_path.unlink()

        s3_list = mgr.list_run_artifacts("run_s31_001", experiment_repository=repo)
        assert len(s3_list) == 1
        assert s3_list[0].verified is False
        assert s3_list[0].lifecycle_state == ArtifactLifecycleState.UNAVAILABLE

        # S3 synced E1 away from stale AVAILABLE state; experiment run remains COMPLETED
        e1_arts = repo.query_artifacts("run_s31_001", verify_availability=False)
        assert e1_arts[0].availability_state == ArtifactAvailabilityState.UNAVAILABLE
        assert repo.get_run("run_s31_001").lifecycle_status == "COMPLETED"
    finally:
        repo.close()
