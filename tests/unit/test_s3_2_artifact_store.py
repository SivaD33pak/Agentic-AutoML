"""Tests for S3.2 — Shared Artifact Store, Identity & Version Safety (XIV-141)."""

from __future__ import annotations

import os
import threading

import pandas as pd
import pytest

from agentic_automl.artifacts import (
    ArtifactError,
    ArtifactErrorCode,
    ArtifactLifecycleState,
    ArtifactManager,
    PipelinePackager,
    SharedArtifactStore,
    issue_packaging_authorization,
)
from agentic_automl.config import ManagedWorkspace, WorkspaceArea
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.evaluation import ModelSelector, SelectionPolicy
from agentic_automl.memory import (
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
from agentic_automl.storage import ensure_directory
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
    intake = dm.ingest_bytes(csv_bytes, filename="s32.csv", dataset_name="s32_ds")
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
def test_s3_2_explicit_versions_conflict_and_staging_recovery(
    isolated_workspace: ManagedWorkspace,
) -> None:
    profile, _, spec, _, fitted, sel, auth, full_hash = _setup_fitted_fixture(isolated_workspace)
    packager = PipelinePackager()
    store = SharedArtifactStore(isolated_workspace)

    pkg1 = packager.prepare_package(
        pipeline=fitted,
        spec=spec,
        selection_record=sel,
        authorization=auth,
        run_id="run_s31_001",
        experiment_id="exp_s31_001",
        correlation_id="corr_s31_001",
        pipeline_config_hash=full_hash,
        artifact_version="1.0",
        artifact_id="art_s32_v1",
        dataset_profile=profile,
    )
    entry1 = store.write_package(pkg1)
    assert entry1.lifecycle_state == ArtifactLifecycleState.UNVERIFIED

    # Silent overwrite on same version or artifact_id must fail safely
    pkg_dup = packager.prepare_package(
        pipeline=fitted,
        spec=spec,
        selection_record=sel,
        authorization=auth,
        run_id="run_s31_001",
        experiment_id="exp_s31_001",
        correlation_id="corr_s31_001",
        pipeline_config_hash=full_hash,
        artifact_version="1.0",
        artifact_id="art_s32_dup",
        dataset_profile=profile,
    )
    with pytest.raises(ArtifactError) as exc_conf:
        store.write_package(pkg_dup)
    assert exc_conf.value.error_info.code == ArtifactErrorCode.VERSION_CONFLICT.value

    # Explicit next version preserves v1.0 intact
    next_ver = store.next_version_for_run("run_s31_001")
    assert next_ver == "2.0"
    pkg2 = packager.prepare_package(
        pipeline=fitted,
        spec=spec,
        selection_record=sel,
        authorization=auth,
        run_id="run_s31_001",
        experiment_id="exp_s31_001",
        correlation_id="corr_s31_001",
        pipeline_config_hash=full_hash,
        artifact_version=next_ver,
        artifact_id="art_s32_v2",
        dataset_profile=profile,
    )
    store.write_package(pkg2)
    entries = store.lookup_by_run_id("run_s31_001")
    assert [e.artifact_version for e in entries] == ["1.0", "2.0"]

    # Partial/staging directory cannot appear verified and cleans up safely
    ensure_directory(
        isolated_workspace,
        "runs/run_s31_001/final_model/.staging_interrupted",
        area=WorkspaceArea.ARTIFACTS,
    )
    cleaned = store.cleanup_incomplete_staging()
    assert cleaned == ("runs/run_s31_001/final_model/.staging_interrupted",)


@pytest.mark.unit
def test_s3_2_concurrent_version_writes_and_shared_e1_reference(
    isolated_workspace: ManagedWorkspace,
) -> None:
    profile, _, spec, _, fitted, sel, auth, full_hash = _setup_fitted_fixture(isolated_workspace)
    packager = PipelinePackager()
    store = SharedArtifactStore(isolated_workspace)

    # Concurrent threads racing on identical version 1.0: exactly one succeeds
    pkgs = [
        packager.prepare_package(
            pipeline=fitted,
            spec=spec,
            selection_record=sel,
            authorization=auth,
            run_id="run_s31_001",
            experiment_id="exp_s31_001",
            correlation_id="corr_s31_001",
            pipeline_config_hash=full_hash,
            artifact_version="1.0",
            artifact_id=f"art_race_{idx}",
            dataset_profile=profile,
        )
        for idx in range(2)
    ]
    results: list[str] = []
    lock = threading.Lock()

    def _write(p) -> None:
        try:
            store.write_package(p)
            with lock:
                results.append("ok")
        except ArtifactError as exc:
            with lock:
                results.append(exc.error_info.code)

    threads = [threading.Thread(target=_write, args=(p,)) for p in pkgs]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert sorted(results) == [ArtifactErrorCode.VERSION_CONFLICT.value, "ok"]

    # Shared E1 reference points to single binary with zero duplicate copies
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
        summary, _, ver_rep, f3_ref = mgr.package_and_verify(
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
        assert ver_rep.verified is True
        assert f3_ref is not None
        e1_arts = repo.query_artifacts("run_s31_001", verify_availability=True)
        assert len(e1_arts) == 1
        assert e1_arts[0].artifact_id == summary.artifact_id
        assert e1_arts[0].logical_locator == summary.logical_locator
        # Only one binary file exists for this artifact under workspace
        joblib_files = list(isolated_workspace.root.rglob("*.joblib"))
        assert len(joblib_files) == 2  # v1.0 from race + v2.0 from manager
        assert not any(
            (isolated_workspace.area_path(WorkspaceArea.EXPERIMENTS)).rglob("*.joblib")
        )
    finally:
        repo.close()


@pytest.mark.unit
def test_s3_2_rejects_symlink_escape_in_store(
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
    paths = mgr.store.resolve_trusted_unit_paths(summary.artifact_id)
    outside = isolated_workspace.root.parent / "outside_evil.joblib"
    outside.write_bytes(b"evil")
    paths.pipeline_path.unlink()
    try:
        os.symlink(outside, paths.pipeline_path)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this Windows host")

    with pytest.raises(ArtifactError) as exc_sym:
        mgr.store.resolve_trusted_unit_paths(summary.artifact_id)
    assert exc_sym.value.error_info.code == ArtifactErrorCode.PATH_UNSAFE.value
