"""Tests for M1.1 — Validation Strategy & Leakage-Safe Split Management (XIV-90)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agentic_automl.contracts import DatasetReference
from agentic_automl.pipelines import PipelineTaskType
from agentic_automl.training import (
    FinalTestAuthorizationToken,
    SplitConfig,
    SplitManager,
    SplitStrategyKind,
    TrainingError,
    TrainingErrorCode,
    TrainingSettings,
    compute_authorization_signature,
)


def _ds_ref() -> DatasetReference:
    return DatasetReference(
        dataset_id="ds_m1_1",
        dataset_version="v1",
        fingerprint_sha256="a" * 64,
        row_count=80,
        column_count=4,
    )


def _clf_df(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "cat": ["a" if i % 2 == 0 else "b" for i in range(n)],
            "target": [1 if i % 3 == 0 else 0 for i in range(n)],
        }
    )


def _reg_df(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    x1 = rng.normal(size=n)
    return pd.DataFrame({"x1": x1, "x2": rng.normal(size=n), "target": 2.5 * x1 + 1.0})


def test_deterministic_stratified_kfold_below_threshold_and_holdout_above() -> None:
    df = _clf_df(80)
    ds = _ds_ref()
    mgr_cv = SplitManager(TrainingSettings(cv_row_threshold=100, default_cv_folds=5))
    b1 = mgr_cv.plan_and_split(
        df,
        target_column="target",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        dataset_reference=ds,
    )
    b2 = mgr_cv.plan_and_split(
        df,
        target_column="target",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        dataset_reference=ds,
    )
    assert b1.manifest.strategy == SplitStrategyKind.STRATIFIED_KFOLD
    assert b1.manifest.n_splits == 5
    assert b1.manifest.split_id == b2.manifest.split_id
    assert b1.manifest.dev_indices_sha256 == b2.manifest.dev_indices_sha256
    assert b1.manifest.test_indices_sha256 == b2.manifest.test_indices_sha256

    # Ensure dev_folds never overlap test_indices.
    dev_all = set(b1.dev_indices().tolist())
    for tr_idx, va_idx in b1.dev_folds():
        assert set(tr_idx.tolist()).isdisjoint(set(va_idx.tolist()))
        assert set(tr_idx.tolist()).issubset(dev_all)
        assert set(va_idx.tolist()).issubset(dev_all)

    # Above threshold -> StratifiedHoldout
    mgr_hold = SplitManager(TrainingSettings(cv_row_threshold=20))
    bh = mgr_hold.plan_and_split(
        df,
        target_column="target",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        dataset_reference=ds,
    )
    assert bh.manifest.strategy == SplitStrategyKind.STRATIFIED_HOLDOUT
    assert bh.manifest.n_splits == 1
    assert bh.manifest.stratified is True


def test_regression_uses_kfold_and_rejects_stratified_explicit_strategy() -> None:
    df = _reg_df(60)
    ds = _ds_ref()
    mgr = SplitManager(TrainingSettings(cv_row_threshold=100, default_cv_folds=4))
    bundle = mgr.plan_and_split(
        df,
        target_column="target",
        task_type=PipelineTaskType.REGRESSION,
        dataset_reference=ds,
    )
    assert bundle.manifest.strategy == SplitStrategyKind.KFOLD
    assert bundle.manifest.stratified is False
    assert bundle.manifest.n_splits == 4

    with pytest.raises(TrainingError) as exc_info:
        mgr.plan_and_split(
            df,
            target_column="target",
            task_type=PipelineTaskType.REGRESSION,
            dataset_reference=ds,
            split_config=SplitConfig(strategy=SplitStrategyKind.STRATIFIED_KFOLD),
        )
    assert exc_info.value.error_info.code == TrainingErrorCode.INVALID_CONFIG.value


def test_final_test_partition_blocked_without_valid_m3_authorization() -> None:
    df = _clf_df(60)
    ds = _ds_ref()
    mgr = SplitManager()
    locked = mgr.plan_and_split(
        df,
        target_column="target",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        dataset_reference=ds,
        allow_final_test_access=False,
    )
    with pytest.raises(TrainingError) as exc_info:
        locked.final_test_partition(
            None,
            run_id="run_1",
            candidate_id="cand_1",
            pipeline_config_hash="b" * 64,
        )
    assert exc_info.value.error_info.code == TrainingErrorCode.FINAL_TEST_UNAUTHORIZED.value

    # Even with allow_final_test_access=True, bad signature or missing token is rejected.
    unlocked = mgr.plan_and_split(
        df,
        target_column="target",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        dataset_reference=ds,
        allow_final_test_access=True,
    )
    bad_token = FinalTestAuthorizationToken(
        authorization_id="auth_001",
        run_id="run_1",
        selection_record_id="sel_001",
        candidate_id="cand_1",
        dataset_id=ds.dataset_id,
        dataset_version=ds.dataset_version,
        dataset_fingerprint_sha256=ds.fingerprint_sha256,
        pipeline_config_hash="b" * 64,
        split_id=unlocked.manifest.split_id,
        signature_sha256="f" * 64,
    )
    with pytest.raises(TrainingError) as bad_exc:
        unlocked.final_test_partition(
            bad_token,
            run_id="run_1",
            candidate_id="cand_1",
            pipeline_config_hash="b" * 64,
        )
    assert bad_exc.value.error_info.code == TrainingErrorCode.FINAL_TEST_UNAUTHORIZED.value

    # Valid signature succeeds and returns disjoint dev and test indices.
    sig = compute_authorization_signature(
        authorization_id="auth_001",
        run_id="run_1",
        selection_record_id="sel_001",
        candidate_id="cand_1",
        dataset_id=ds.dataset_id,
        dataset_version=ds.dataset_version,
        dataset_fingerprint_sha256=ds.fingerprint_sha256,
        pipeline_config_hash="b" * 64,
        split_id=unlocked.manifest.split_id,
        issued_by="M3",
    )
    good_token = bad_token.model_copy(update={"signature_sha256": sig})
    dev_idx, test_idx = unlocked.final_test_partition(
        good_token,
        run_id="run_1",
        candidate_id="cand_1",
        pipeline_config_hash="b" * 64,
    )
    assert len(dev_idx) + len(test_idx) == len(df)
    assert set(dev_idx.tolist()).isdisjoint(set(test_idx.tolist()))
