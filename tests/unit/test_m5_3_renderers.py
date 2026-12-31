"""Tests for M5.3 — Structured 10-Section Report & HTML/JSON Renderers (XIV-112)."""

from __future__ import annotations

from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import (
    ArtifactKind,
    ArtifactReference,
    DatasetReference,
    deserialize_contract_json,
)
from agentic_automl.evaluation import ModelSelector, SelectionPolicy
from agentic_automl.pipelines import PipelineTaskType
from agentic_automl.reporting import (
    ExperimentReport,
    ReportController,
    ReportStatus,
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


def test_html_xss_escaping_missing_final_test_notice_and_versioning(
    isolated_workspace: ManagedWorkspace,
) -> None:
    ds = DatasetReference(
        dataset_id="ds_m5_3",
        dataset_version="v1",
        fingerprint_sha256="a" * 64,
        row_count=60,
        column_count=4,
    )
    tr = TrainingResult(
        run_id="run_m5_3",
        experiment_id="exp_m5_3",
        candidate_id="cand_xss_test",
        correlation_id="corr_m5_3",
        status=TrainingJobStatus.SUCCEEDED,
        dataset_reference=ds,
        target_column="y",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        pipeline_spec_version="1.0",
        registry_version="p1-1.0",
        pipeline_config_hash="c" * 64,
        estimator_id="clf_random_forest",
        metric_identity=MetricIdentity(
            metric_name="f1",
            direction=MetricDirection.MAXIMIZE,
            averaging="binary",
            task_type=PipelineTaskType.BINARY_CLASSIFICATION,
            validation_protocol=SplitStrategyKind.STRATIFIED_KFOLD,
            split_id="b" * 64,
            dataset_version="v1",
            pipeline_config_hash="c" * 64,
            partition_label=PartitionLabel.VALIDATION,
        ),
        validation_metrics=MetricScoreSet(
            primary_metric_name="f1", primary_score=0.91, metrics={"f1": 0.91}
        ),
        diagnostics=TrainingDiagnostics(warnings=("Check <script>alert(1)</script>",)),
        random_seed=42,
        duration_seconds=0.5,
    )
    sel = ModelSelector().compare_and_select(
        run_id="run_m5_3",
        correlation_id="corr_m5_3",
        dataset_reference=ds,
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        policy=SelectionPolicy(primary_metric="f1", direction=MetricDirection.MAXIMIZE),
        training_results=[tr],
    )
    s3_ref = ArtifactReference(
        artifact_id="art_model_1",
        kind=ArtifactKind.MODEL_PIPELINE,
        logical_name="selected_model.zip",
        run_id="run_m5_3",
        candidate_id=tr.candidate_id,
        logical_locator="artifacts/models/selected_model.zip",
    )

    ctrl = ReportController()
    out1 = ctrl.generate_report(
        run_id="run_m5_3",
        correlation_id="corr_m5_3",
        training_results=[tr],
        selection_record=sel,
        artifact_references=[s3_ref],
        workspace=isolated_workspace,
    )
    assert out1.report.report_status == ReportStatus.COMPLETE_WITH_WARNINGS
    assert out1.report.final_test_evaluated is False
    assert "NOT run" in out1.report.final_test_status_message
    assert "<script>alert(1)</script>" not in out1.html_content
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in out1.html_content
    assert out1.html_artifact_ref is not None
    assert out1.json_artifact_ref is not None
    assert (isolated_workspace.root / out1.html_artifact_ref.logical_locator).is_file()

    # JSON round-trip succeeds cleanly.
    restored = deserialize_contract_json(
        ExperimentReport,
        out1.json_content,
        expected_schema_name="m5.experiment_report",
    )
    assert restored.report_id == out1.report.report_id

    # Report v2 supersedes v1 without overwriting v1.
    out2 = ctrl.generate_report(
        run_id="run_m5_3",
        correlation_id="corr_m5_3",
        training_results=[tr],
        selection_record=sel,
        report_version=2,
        supersedes_report_id=out1.report.report_id,
    )
    assert out2.report.report_version == 2
    assert out2.report.supersedes_report_id == out1.report.report_id
