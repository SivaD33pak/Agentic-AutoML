"""T1.2 — Shared Contracts, Metrics, Splits & Storage Boundary Tests (XIV-150)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from agentic_automl.contracts import (
    ArtifactKind,
    ArtifactReference,
    BudgetReference,
    ChecksumInfo,
    ConfigReference,
    DatasetReference,
    ErrorCategory,
    ErrorInfo,
    ErrorSeverity,
    EventCategory,
    PrivacyDecisionReference,
    PrivacyDecisionStatus,
    RunContext,
    RunContextSnapshot,
    RunEvent,
)
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.pipelines import PipelineTaskType
from agentic_automl.storage import (
    StorageErrorCode,
    atomic_write_text,
    cleanup_interrupted_temp_files,
    load_json_state,
    save_json_state,
)
from agentic_automl.training import (
    EvaluationService,
    SplitConfig,
    SplitManager,
    SplitStrategyKind,
    TrainingError,
    TrainingErrorCode,
    build_metric_identity,
    get_metric_direction,
    resolve_primary_metric,
)
from agentic_automl.training.schemas import MetricDirection, PartitionLabel


def test_f3_contracts_reject_malformed_and_round_trip_valid(
    sample_run_context: RunContext,
) -> None:
    dumped = sample_run_context.model_dump_json()
    reloaded = RunContext.model_validate_json(dumped)
    assert reloaded.run_id == sample_run_context.run_id
    assert reloaded.dataset_reference.fingerprint_sha256 == "a" * 64

    with pytest.raises(ValidationError):
        RunContext.model_validate_json(json.dumps({"run_id": ""}))

    with pytest.raises(ValidationError):
        DatasetReference(
            dataset_id="ds_1",
            dataset_version="v1",
            fingerprint_sha256="not_a_sha256",
            row_count=10,
            column_count=2,
        )

    with pytest.raises(ValidationError):
        BudgetReference(
            budget_id="b1",
            timeout_seconds=-5.0,
            max_candidates=1,
            max_trials=1,
        )

    err = ErrorInfo(
        code="T1.VALIDATION_ERROR",
        message="Invalid synthetic payload",
        category=ErrorCategory.VALIDATION,
        severity=ErrorSeverity.ERROR,
        producer="T1",
    )
    err_round = ErrorInfo.model_validate_json(err.model_dump_json())
    assert err_round.code == "T1.VALIDATION_ERROR"

    evt = RunEvent(
        event_type="t1.check",
        category=EventCategory.TASK,
        occurred_at=datetime(2026, 12, 31, tzinfo=UTC),
        producer="T1",
        run_id="run_fixture_001",
        correlation_id="corr_fixture_001",
        payload={"check": "ok"},
    )
    assert RunEvent.model_validate_json(evt.model_dump_json()).event_type == "t1.check"

    ref = ArtifactReference(
        artifact_id="art_001",
        kind=ArtifactKind.MODEL_PIPELINE,
        logical_name="model_pipeline.joblib",
        run_id="run_fixture_001",
        logical_locator="artifacts/art_001/model_pipeline.joblib",
        checksum=ChecksumInfo(digest="b" * 64),
    )
    assert ArtifactReference.model_validate_json(ref.model_dump_json()).artifact_id == "art_001"

    with pytest.raises(ValidationError):
        PrivacyDecisionReference(
            decision_id="p1",
            status=PrivacyDecisionStatus.APPROVED,
            policy_version="d4-1.0",
            dataset_version="v1",
            decided_at=datetime(2026, 12, 31, tzinfo=UTC),
            extra_forbidden="nope",  # type: ignore[call-arg]
        )

    snap = RunContextSnapshot(
        snapshot_id="snap_001",
        sequence_number=1,
        parent_snapshot_id="snap_000",
        context=sample_run_context,
    )
    assert snap.sequence_number == 1
    assert ConfigReference(config_version="1.0", environment="testing").environment == "testing"


def test_metrics_resolution_direction_evaluation_and_error_paths(
    isolated_workspace, synthetic_classification_csv: Path
) -> None:
    assert resolve_primary_metric(None, PipelineTaskType.BINARY_CLASSIFICATION) == "f1"
    assert resolve_primary_metric(None, PipelineTaskType.MULTICLASS_CLASSIFICATION) == "f1_macro"
    assert resolve_primary_metric(None, PipelineTaskType.REGRESSION) == "rmse"
    assert resolve_primary_metric("ROC_AUC", PipelineTaskType.BINARY_CLASSIFICATION) == "roc_auc"
    assert get_metric_direction("rmse") == MetricDirection.MINIMIZE
    assert get_metric_direction("roc_auc") == MetricDirection.MAXIMIZE

    with pytest.raises(TrainingError) as exc_bad:
        resolve_primary_metric("rmse", PipelineTaskType.BINARY_CLASSIFICATION)
    assert exc_bad.value.error_info.code == TrainingErrorCode.INVALID_CONFIG.value

    with pytest.raises(TrainingError) as exc_bad_reg:
        resolve_primary_metric("f1", PipelineTaskType.REGRESSION)
    assert exc_bad_reg.value.error_info.code == TrainingErrorCode.INVALID_CONFIG.value

    id_multi = build_metric_identity(
        metric_name="roc_auc",
        task_type=PipelineTaskType.MULTICLASS_CLASSIFICATION,
        validation_protocol=SplitStrategyKind.STRATIFIED_KFOLD,
        split_id="0" * 64,
        dataset_version="v1",
        pipeline_config_hash="c" * 64,
        partition_label=PartitionLabel.VALIDATION,
    )
    assert id_multi.multiclass_mode == "ovr"

    svc = EvaluationService()
    # Regression evaluation and finite/nan checks
    reg_scores = svc.evaluate_predictions(
        y_true=np.array([10.0, 20.0, 30.0, 40.0]),
        y_pred=np.array([11.0, 19.0, 31.0, 39.0]),
        y_proba=None,
        y_score=None,
        classes=None,
        task_type=PipelineTaskType.REGRESSION,
        primary_metric="rmse",
    )
    assert reg_scores.primary_score == pytest.approx(1.0)
    assert reg_scores.metrics["mae"] == pytest.approx(1.0)
    assert reg_scores.metrics["r2"] is not None

    with pytest.raises(TrainingError) as exc_nan:
        svc.evaluate_predictions(
            y_true=np.array([1.0, 2.0]),
            y_pred=np.array([1.0, np.inf]),
            y_proba=None,
            y_score=None,
            classes=None,
            task_type=PipelineTaskType.REGRESSION,
            primary_metric="rmse",
        )
    assert exc_nan.value.error_info.code == TrainingErrorCode.INVALID_PREDICTIONS.value

    with pytest.raises(TrainingError) as exc_len:
        svc.evaluate_predictions(
            y_true=np.array([1, 0, 1]),
            y_pred=np.array([1, 0]),
            y_proba=None,
            y_score=None,
            classes=None,
            task_type=PipelineTaskType.BINARY_CLASSIFICATION,
            primary_metric="f1",
        )
    assert exc_len.value.error_info.code == TrainingErrorCode.INVALID_PREDICTIONS.value

    # Check imbalanced accuracy warning via real D2 profile
    dm = DatasetManager(isolated_workspace)
    imb_csv = isolated_workspace.resolve_path("temp/imb_test.csv")
    imb_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = ["f1,target"] + [f"{i},{1 if i == 0 else 0}" for i in range(25)]
    imb_csv.write_text("\n".join(rows), encoding="utf-8")
    intake = dm.ingest_local_path(imb_csv)
    assert intake.version_record is not None
    profile = DatasetProfiler().profile_dataset(
        dm,
        dataset_id=intake.version_record.dataset_id,
        version_id=intake.version_record.version_id,
        target_column="target",
    )
    warn = svc.check_imbalanced_accuracy_warning(
        primary_metric="accuracy",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        dataset_profile=profile,
    )
    assert warn is not None
    assert "accuracy" in warn.lower()

    # Verify TaskAnalyzer + request resolution works deterministically too
    req = build_normalized_request(
        request_id="req_t12",
        version_record=intake.version_record,
        objective_original="Predict rare target",
        target_column="target",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, profile)
    resolved_m = resolve_primary_metric(
        None, PipelineTaskType.BINARY_CLASSIFICATION, task_assessment=task
    )
    assert resolved_m == "f1"


def test_split_manager_determinism_test_isolation_and_error_bounds() -> None:
    ds_ref = DatasetReference(
        dataset_id="ds_split",
        dataset_version="v1",
        fingerprint_sha256="d" * 64,
        row_count=24,
        column_count=3,
    )
    df = pd.DataFrame(
        {
            "x1": np.arange(24, dtype=float),
            "x2": np.linspace(0.0, 1.0, 24),
            "y": [i % 2 for i in range(24)],
        }
    )
    mgr = SplitManager()
    b1 = mgr.plan_and_split(
        df,
        target_column="y",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        dataset_reference=ds_ref,
        split_config=SplitConfig(test_size=0.25, n_splits=3, random_seed=42),
    )
    b2 = mgr.plan_and_split(
        df,
        target_column="y",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        dataset_reference=ds_ref,
        split_config=SplitConfig(test_size=0.25, n_splits=3, random_seed=42),
    )
    assert b1.manifest.split_id == b2.manifest.split_id
    assert np.array_equal(b1.dev_indices(), b2.dev_indices())
    for (tr, va) in b1.dev_folds():
        assert set(tr).isdisjoint(set(va))
        assert set(tr).isdisjoint(set(b1._test_indices))
        assert set(va).isdisjoint(set(b1._test_indices))

    with pytest.raises(TrainingError) as exc_unauth:
        b1.final_test_partition(
            None,
            run_id="r1",
            candidate_id="c1",
            pipeline_config_hash="e" * 64,
        )
    assert exc_unauth.value.error_info.code == TrainingErrorCode.FINAL_TEST_UNAUTHORIZED.value

    # Missing target or too few rows
    with pytest.raises(TrainingError):
        mgr.plan_and_split(
            df.iloc[:4],
            target_column="y",
            task_type=PipelineTaskType.BINARY_CLASSIFICATION,
            dataset_reference=ds_ref,
        )

    with pytest.raises(TrainingError):
        mgr.plan_and_split(
            df,
            target_column="y",
            task_type=PipelineTaskType.REGRESSION,
            dataset_reference=ds_ref,
            split_config=SplitConfig(strategy=SplitStrategyKind.STRATIFIED_KFOLD),
        )


def test_storage_atomic_and_json_recovery_boundary_paths(isolated_workspace) -> None:
    res = save_json_state(isolated_workspace, "temp/t12/state.json", {"ok": True})
    assert res.ok

    # Create an interrupted temp file matching ST1 pattern and ensure recovery cleans it
    state_dir = isolated_workspace.resolve_path("temp/t12")
    stale = state_dir / ".st1_tmp_interrupted.tmp"
    stale.write_text("partial", encoding="utf-8")

    loaded = load_json_state(isolated_workspace, "temp/t12/state.json", cleanup_temp_files=True)
    assert loaded.ok and loaded.exists and loaded.data == {"ok": True}
    assert loaded.recovered_temp_files >= 1
    assert not stale.exists()

    # Corrupt JSON must not silently return {}
    corrupt_out = atomic_write_text(isolated_workspace, "temp/t12/corrupt.json", "{bad json")
    assert corrupt_out.ok
    bad_load = load_json_state(isolated_workspace, "temp/t12/corrupt.json")
    assert not bad_load.ok
    assert bad_load.error is not None
    assert bad_load.error.code == StorageErrorCode.CORRUPTION_DETECTED.value

    cleanup_out = cleanup_interrupted_temp_files(isolated_workspace, "temp/t12")
    assert cleanup_out.ok
