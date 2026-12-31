"""Tests for S3.3 — Integrity Verification, Trusted Loading & Smoke Test (XIV-142)."""

from __future__ import annotations

import pandas as pd
import pytest

from agentic_automl.artifacts import (
    ArtifactError,
    ArtifactErrorCode,
    ArtifactLifecycleState,
    ArtifactManager,
    issue_packaging_authorization,
    reject_untrusted_artifact_path,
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
    intake = dm.ingest_bytes(csv_bytes, filename="s33.csv", dataset_name="s33_ds")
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
def test_s3_3_verification_gates_pass_classification_and_regression(
    isolated_workspace: ManagedWorkspace,
) -> None:
    # Classification
    profile, _, spec, _, fitted, sel, auth, full_hash = _setup_fitted_fixture(isolated_workspace)
    mgr = ArtifactManager(isolated_workspace)
    summary, _, report, _ = mgr.package_and_verify(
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
    assert report.verified is True
    assert report.distinguished_from_experiment_outcome is True
    assert summary.lifecycle_state == ArtifactLifecycleState.VERIFIED_AVAILABLE
    assert len(report.checks) == 5
    assert all(c.status.value == "passed" for c in report.checks)
    assert "not prove" in report.security_note.lower()

    # Regression
    dm = DatasetManager(isolated_workspace)
    reg_bytes = "\n".join(
        ["x1,y", *[f"{float(i)},{float(i) * 2.5 + 1.0}" for i in range(24)]]
    ).encode("utf-8")
    intake = dm.ingest_bytes(reg_bytes, filename="reg_s33.csv", dataset_name="reg_s33")
    ver = intake.version_record
    assert ver is not None
    reg_prof = DatasetProfiler().profile_dataset(
        dm, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="y"
    )
    reg_req = build_normalized_request(
        request_id="req_reg_s33",
        version_record=ver,
        objective_original="Predict continuous target y via regression",
        target_column="y",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.REGRESSION,
    )
    reg_task = TaskAnalyzer().assess(reg_req, reg_prof)
    reg_spec = PipelineSpecification(
        candidate_id="cand_reg_001",
        run_id="run_reg_s33",
        task_id="task_reg_s33",
        dataset_reference=ver.to_f3_reference(),
        target_column="y",
        task_type=PipelineTaskType.REGRESSION,
        columns=ColumnGroupSpec(numerical_columns=("x1",), categorical_columns=()),
        preprocessing=PreprocessingSpec(
            enabled=True,
            numerical_steps=(
                StepSpec(component_id="num_imputer_median"),
                StepSpec(component_id="scaler_standard"),
            ),
        ),
        estimator=EstimatorSpec(component_id="reg_ridge"),
    )
    reg_asm = build_and_assemble_pipeline(
        reg_spec, dataset_profile=reg_prof, task_assessment=reg_task
    )
    assert reg_asm.pipeline is not None
    reg_hash = reg_asm.result.full_config_hash
    assert reg_hash is not None
    df_reg = pd.read_csv(dm.resolve_version_file(ver.dataset_id, ver.version_id))
    reg_fitted = reg_asm.pipeline.fit(df_reg[["x1"]], df_reg["y"])
    reg_tr = TrainingResult(
        run_id="run_reg_s33",
        experiment_id="exp_reg_s33",
        candidate_id="cand_reg_001",
        correlation_id="corr_reg_s33",
        status=TrainingJobStatus.SUCCEEDED,
        dataset_reference=ver.to_f3_reference(),
        target_column="y",
        task_type=PipelineTaskType.REGRESSION,
        pipeline_spec_version=reg_spec.spec_version,
        registry_version=reg_spec.registry_version,
        pipeline_config_hash=reg_hash,
        estimator_id="reg_ridge",
        metric_identity=MetricIdentity(
            metric_name="rmse",
            direction=MetricDirection.MINIMIZE,
            task_type=PipelineTaskType.REGRESSION,
            validation_protocol=SplitStrategyKind.HOLDOUT,
            split_id="e" * 64,
            dataset_version=ver.version_id,
            pipeline_config_hash=reg_hash,
            partition_label=PartitionLabel.VALIDATION,
        ),
        train_metrics=MetricScoreSet(
            primary_metric_name="rmse", primary_score=0.1, metrics={"rmse": 0.1}
        ),
        validation_metrics=MetricScoreSet(
            primary_metric_name="rmse", primary_score=0.2, metrics={"rmse": 0.2}
        ),
        diagnostics=TrainingDiagnostics(),
        random_seed=42,
        same_pipeline_object_verified=True,
        duration_seconds=0.05,
    )
    reg_sel = ModelSelector().compare_and_select(
        run_id="run_reg_s33",
        correlation_id="corr_reg_s33",
        dataset_reference=ver.to_f3_reference(),
        task_type=PipelineTaskType.REGRESSION,
        policy=SelectionPolicy(primary_metric="rmse", direction=MetricDirection.MINIMIZE),
        training_results=[reg_tr],
    )
    from agentic_automl.artifacts import issue_packaging_authorization

    reg_auth = issue_packaging_authorization(
        run_id="run_reg_s33",
        selection_record_id=reg_sel.selection_record_id,
        candidate_id="cand_reg_001",
        experiment_id="exp_reg_s33",
        dataset_reference=ver.to_f3_reference(),
        pipeline_config_hash=reg_hash,
    )
    _, _, reg_report, _ = mgr.package_and_verify(
        pipeline=reg_fitted,
        spec=reg_spec,
        selection_record=reg_sel,
        authorization=reg_auth,
        run_id="run_reg_s33",
        experiment_id="exp_reg_s33",
        correlation_id="corr_reg_s33",
        pipeline_config_hash=reg_hash,
        dataset_profile=reg_prof,
    )
    assert reg_report.verified is True


@pytest.mark.unit
def test_s3_3_detects_corruption_tampered_manifest_and_untrusted_loads(
    isolated_workspace: ManagedWorkspace,
) -> None:
    profile, _, spec, _, fitted, sel, auth, full_hash = _setup_fitted_fixture(isolated_workspace)
    mgr = ArtifactManager(isolated_workspace)
    summary, manifest, _, _ = mgr.package_and_verify(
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

    # 1. Untrusted arbitrary external serialized file rejected
    ext_file = isolated_workspace.root.parent / "uploaded_untrusted.joblib"
    ext_file.write_bytes(b"malicious_pickle_bytes")
    with pytest.raises(ArtifactError) as exc_untrusted:
        reject_untrusted_artifact_path(ext_file)
    assert exc_untrusted.value.error_info.code == ArtifactErrorCode.UNTRUSTED_ARTIFACT.value

    # 2. Tamper manifest trusted_producer -> fails manifest consistency
    paths = mgr.store.resolve_trusted_unit_paths(summary.artifact_id)
    orig_manifest_text = paths.manifest_path.read_text(encoding="utf-8")
    tampered = manifest.model_copy(update={"trusted_producer": "external.untrusted"})
    paths.manifest_path.write_text(tampered.model_dump_json(indent=2), encoding="utf-8")
    rep_man = mgr.verifier.verify_stored_artifact(mgr.store, summary.artifact_id)
    assert rep_man.verified is False
    assert rep_man.error is not None
    assert rep_man.error.code == ArtifactErrorCode.MANIFEST_INVALID.value

    # Restore manifest, corrupt a single byte of model_pipeline.joblib -> checksum fails
    paths.manifest_path.write_text(orig_manifest_text, encoding="utf-8")
    raw_bytes = bytearray(paths.pipeline_path.read_bytes())
    raw_bytes[0] ^= 0xFF
    paths.pipeline_path.write_bytes(bytes(raw_bytes))

    rep_corrupt = mgr.verifier.verify_stored_artifact(mgr.store, summary.artifact_id)
    assert rep_corrupt.verified is False
    assert rep_corrupt.lifecycle_state == ArtifactLifecycleState.VERIFICATION_FAILED
    assert rep_corrupt.error is not None
    assert rep_corrupt.error.code == ArtifactErrorCode.CHECKSUM_MISMATCH.value

    with pytest.raises(ArtifactError):
        mgr.load_verified_pipeline(summary.artifact_id)
