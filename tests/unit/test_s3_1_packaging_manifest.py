"""Tests for S3.1 — Authorized Finalized Pipeline Packaging & Manifest (XIV-140)."""

from __future__ import annotations

import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from agentic_automl.artifacts import (
    ArtifactError,
    ArtifactErrorCode,
    PipelinePackager,
    issue_packaging_authorization,
)
from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import ArtifactKind, ArtifactReference, ChecksumInfo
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
    intake = dm.ingest_bytes(csv_bytes, filename="s31.csv", dataset_name="s31_ds")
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

    split_id = "c" * 64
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
            split_id=split_id,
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
def test_s3_1_valid_packaging_and_manifest_provenance(
    isolated_workspace: ManagedWorkspace,
) -> None:
    profile, _, spec, _, fitted, sel, auth, full_hash = _setup_fitted_fixture(isolated_workspace)
    packager = PipelinePackager()
    pkg = packager.prepare_package(
        pipeline=fitted,
        spec=spec,
        selection_record=sel,
        authorization=auth,
        run_id="run_s31_001",
        experiment_id="exp_s31_001",
        correlation_id="corr_s31_001",
        pipeline_config_hash=full_hash,
        dataset_profile=profile,
        report_reference=ArtifactReference(
            artifact_id="art_rep_001",
            kind=ArtifactKind.REPORT_HTML,
            logical_name="report.html",
            checksum=ChecksumInfo(digest="d" * 64),
            logical_locator="artifacts/reports/report.html",
        ),
    )

    m = pkg.manifest
    assert m.artifact_id.startswith("art_")
    assert m.run_id == "run_s31_001"
    assert m.experiment_id == "exp_s31_001"
    assert m.candidate_id == "cand_s31_win"
    assert m.estimator_id == "clf_logistic_regression"
    assert m.model_family == "linear_model"
    assert [c.name for c in m.input_feature_schema.columns] == ["num1", "cat1"]
    assert m.evaluation_reference.validation_score == pytest.approx(0.85)
    assert m.evaluation_reference.final_test_evaluated is False
    # Missing optional fields marked unavailable rather than fabricated
    assert "config_reference" in m.unavailable_provenance_fields
    assert "final_test_score" in m.evaluation_reference.unavailable_fields
    # No raw dataset rows or host workspace path
    raw_json = m.model_dump_json()
    assert str(isolated_workspace.root) not in raw_json
    assert "synthetic" not in raw_json


@pytest.mark.unit
def test_s3_1_rejects_unauthorized_intermediate_unfitted_and_mismatch(
    isolated_workspace: ManagedWorkspace,
) -> None:
    profile, _, spec, assembled, fitted, sel, auth, full_hash = _setup_fitted_fixture(
        isolated_workspace
    )
    packager = PipelinePackager()

    # 1. Missing A1 authorization
    with pytest.raises(ArtifactError) as exc_no_auth:
        packager.prepare_package(
            pipeline=fitted,
            spec=spec,
            selection_record=sel,
            authorization=None,
            run_id="run_s31_001",
            experiment_id="exp_s31_001",
            correlation_id="corr_s31_001",
            pipeline_config_hash=full_hash,
        )
    assert exc_no_auth.value.error_info.code == ArtifactErrorCode.UNAUTHORIZED_PACKAGING.value

    # 2. Tampered authorization signature
    tampered_auth = auth.model_copy(update={"signature_sha256": "0" * 64})
    with pytest.raises(ArtifactError) as exc_bad_sig:
        packager.prepare_package(
            pipeline=fitted,
            spec=spec,
            selection_record=sel,
            authorization=tampered_auth,
            run_id="run_s31_001",
            experiment_id="exp_s31_001",
            correlation_id="corr_s31_001",
            pipeline_config_hash=full_hash,
        )
    assert exc_bad_sig.value.error_info.code == ArtifactErrorCode.UNAUTHORIZED_PACKAGING.value

    # 3. Intermediate / non-selected candidate rejected
    other_spec = spec.model_copy(update={"candidate_id": "cand_intermediate"})
    with pytest.raises(ArtifactError) as exc_inter:
        packager.prepare_package(
            pipeline=fitted,
            spec=other_spec,
            selection_record=sel,
            authorization=auth,
            run_id="run_s31_001",
            experiment_id="exp_s31_001",
            correlation_id="corr_s31_001",
            pipeline_config_hash=full_hash,
        )
    assert exc_inter.value.error_info.code == ArtifactErrorCode.UNAUTHORIZED_PACKAGING.value

    # 4. Unfitted pipeline rejected (never refit)
    from sklearn.base import clone

    unfitted_pipe = clone(fitted)
    with pytest.raises(ArtifactError) as exc_unfit:
        packager.prepare_package(
            pipeline=unfitted_pipe,
            spec=spec,
            selection_record=sel,
            authorization=auth,
            run_id="run_s31_001",
            experiment_id="exp_s31_001",
            correlation_id="corr_s31_001",
            pipeline_config_hash=full_hash,
        )
    assert exc_unfit.value.error_info.code == ArtifactErrorCode.UNFITTED_PIPELINE.value

    # 5. Incomplete pipeline (missing preprocessing step) rejected
    bare_est = LogisticRegression().fit([[0.0], [1.0]], [0, 1])
    with pytest.raises(ArtifactError) as exc_inc:
        packager.prepare_package(
            pipeline=bare_est,
            spec=spec,
            selection_record=sel,
            authorization=auth,
            run_id="run_s31_001",
            experiment_id="exp_s31_001",
            correlation_id="corr_s31_001",
            pipeline_config_hash=full_hash,
        )
    assert exc_inc.value.error_info.code == ArtifactErrorCode.INCOMPLETE_PIPELINE.value

    # 6. Schema mismatch (pipeline trained on wrong column name)
    wrong_pipe = Pipeline(
        [("imp", SimpleImputer()), ("est", LogisticRegression())]
    ).fit(pd.DataFrame({"wrong_col": [1.0, 2.0, 3.0, 4.0]}), [0, 1, 0, 1])
    with pytest.raises(ArtifactError) as exc_schema:
        packager.prepare_package(
            pipeline=wrong_pipe,
            spec=spec,
            selection_record=sel,
            authorization=auth,
            run_id="run_s31_001",
            experiment_id="exp_s31_001",
            correlation_id="corr_s31_001",
            pipeline_config_hash=full_hash,
            dataset_profile=profile,
        )
    assert exc_schema.value.error_info.code == ArtifactErrorCode.SCHEMA_MISMATCH.value
