"""M1.1 — Deterministic, leakage-safe split management and final-test isolation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from agentic_automl.contracts import DatasetReference, ErrorCategory
from agentic_automl.pipelines import PipelineTaskType
from agentic_automl.training.schemas import (
    FinalTestAuthorizationToken,
    SplitConfig,
    SplitManifest,
    SplitStrategyKind,
    TrainingError,
    TrainingErrorCode,
    make_training_error,
    verify_final_test_authorization,
)
from agentic_automl.training.settings import TrainingSettings

_CLASSIFICATION_TASKS = frozenset(
    {
        PipelineTaskType.BINARY_CLASSIFICATION,
        PipelineTaskType.MULTICLASS_CLASSIFICATION,
    }
)


def _hash_indices(indices: np.ndarray) -> str:
    payload = ",".join(str(int(i)) for i in indices.tolist()).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _compute_split_id(
    *,
    dataset_reference: DatasetReference,
    target_column: str,
    strategy: SplitStrategyKind,
    n_splits: int,
    random_seed: int,
    total_rows: int,
    dev_indices_sha256: str,
    test_indices_sha256: str,
) -> str:
    payload = {
        "dataset_id": dataset_reference.dataset_id,
        "dataset_version": dataset_reference.dataset_version,
        "fingerprint_sha256": dataset_reference.fingerprint_sha256,
        "target_column": target_column,
        "strategy": strategy.value,
        "n_splits": n_splits,
        "random_seed": random_seed,
        "total_rows": total_rows,
        "dev_indices_sha256": dev_indices_sha256,
        "test_indices_sha256": test_indices_sha256,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class SplitBundle:
    """Leakage-safe partition container isolating untouched final-test indices behind M3 auth."""

    manifest: SplitManifest
    dataset_reference: DatasetReference
    _dev_indices: np.ndarray
    _test_indices: np.ndarray
    _folds: tuple[tuple[np.ndarray, np.ndarray], ...]
    _allow_final_test_access: bool = False

    def dev_indices(self) -> np.ndarray:
        """Return a copy of development indices (never includes final test indices)."""
        return self._dev_indices.copy()

    def dev_folds(self) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
        """Return copies of (train_indices, val_indices) strictly within development data."""
        return tuple((tr.copy(), va.copy()) for tr, va in self._folds)

    def final_test_partition(
        self,
        authorization: FinalTestAuthorizationToken | None,
        *,
        run_id: str,
        candidate_id: str,
        pipeline_config_hash: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Release (dev_indices, test_indices) ONLY when M3 authorization verifies cleanly."""
        if not self._allow_final_test_access:
            raise TrainingError(
                make_training_error(
                    TrainingErrorCode.FINAL_TEST_UNAUTHORIZED,
                    "Untouched final test partition is locked during development/optimization",
                    category=ErrorCategory.PRIVACY,
                )
            )
        ok, reason = verify_final_test_authorization(
            authorization,
            run_id=run_id,
            candidate_id=candidate_id,
            dataset_reference=self.dataset_reference,
            pipeline_config_hash=pipeline_config_hash,
            split_id=self.manifest.split_id,
        )
        if not ok:
            raise TrainingError(
                make_training_error(
                    TrainingErrorCode.FINAL_TEST_UNAUTHORIZED,
                    reason or "Invalid M3 final-test authorization",
                    category=ErrorCategory.PRIVACY,
                )
            )
        return self._dev_indices.copy(), self._test_indices.copy()


class SplitManager:
    """Deterministic split selector enforcing leakage-safe CV/holdout and test isolation."""

    def __init__(self, settings: TrainingSettings | None = None) -> None:
        self._settings = settings if settings is not None else TrainingSettings()

    @property
    def settings(self) -> TrainingSettings:
        return self._settings

    def plan_and_split(
        self,
        df: pd.DataFrame,
        *,
        target_column: str,
        task_type: PipelineTaskType,
        dataset_reference: DatasetReference,
        split_config: SplitConfig | None = None,
        allow_final_test_access: bool = False,
    ) -> SplitBundle:
        """Create deterministic dev/validation folds and isolated final-test partition."""
        cfg = split_config if split_config is not None else SplitConfig()
        if target_column not in df.columns:
            raise TrainingError(
                make_training_error(
                    TrainingErrorCode.INCOMPATIBLE_INPUT,
                    "Target column is missing from dataset",
                    category=ErrorCategory.VALIDATION,
                )
            )

        y = df[target_column]
        if y.isna().any():
            raise TrainingError(
                make_training_error(
                    TrainingErrorCode.INCOMPATIBLE_INPUT,
                    "Target column contains missing values; cannot construct modeling splits",
                    category=ErrorCategory.VALIDATION,
                )
            )

        total_rows = len(df)
        if total_rows < 6:
            raise TrainingError(
                make_training_error(
                    TrainingErrorCode.SPLIT_FAILED,
                    f"Dataset requires at least 6 rows for dev/val/test splitting "
                    f"(got {total_rows})",
                    category=ErrorCategory.VALIDATION,
                )
            )

        seed = (
            cfg.random_seed if cfg.random_seed is not None else self._settings.default_random_seed
        )
        test_size = (
            cfg.test_size if cfg.test_size is not None else self._settings.default_test_size
        )
        val_size = cfg.val_size if cfg.val_size is not None else self._settings.holdout_val_size
        is_clf = task_type in _CLASSIFICATION_TASKS
        warnings: list[str] = []

        all_indices = np.arange(total_rows, dtype=np.int64)
        stratify_outer: Any = None
        if is_clf:
            counts = y.value_counts(dropna=False)
            min_count = int(counts.min()) if len(counts) > 0 else 0
            test_rows_est = max(1, int(round(total_rows * test_size)))
            if min_count >= 2 and test_rows_est >= len(counts):
                stratify_outer = y.to_numpy()
            else:
                warnings.append(
                    "Outer final-test split downgraded to unstratified due to rare class count"
                )

        try:
            dev_idx, test_idx = train_test_split(
                all_indices,
                test_size=test_size,
                random_state=seed,
                stratify=stratify_outer,
            )
        except Exception as exc:
            raise TrainingError(
                make_training_error(
                    TrainingErrorCode.SPLIT_FAILED,
                    f"Failed to create outer dev/test split: {type(exc).__name__}",
                    category=ErrorCategory.EXECUTION,
                )
            ) from exc

        dev_idx = np.sort(dev_idx)
        test_idx = np.sort(test_idx)
        dev_rows = len(dev_idx)
        if dev_rows < 4:
            raise TrainingError(
                make_training_error(
                    TrainingErrorCode.SPLIT_FAILED,
                    f"Development partition too small ({dev_rows} rows) for validation splits",
                    category=ErrorCategory.VALIDATION,
                )
            )

        y_dev = y.iloc[dev_idx]
        dev_min_class = int(y_dev.value_counts().min()) if is_clf else 0
        want_stratify = cfg.stratify if cfg.stratify is not None else is_clf
        if not is_clf and cfg.stratify is True:
            warnings.append("Stratification requested for regression; ignored")
            want_stratify = False

        # Choose strategy deterministically from configurable thresholds unless explicitly set.
        if cfg.strategy is not None:
            chosen = cfg.strategy
            if not is_clf and chosen in {
                SplitStrategyKind.STRATIFIED_HOLDOUT,
                SplitStrategyKind.STRATIFIED_KFOLD,
            }:
                raise TrainingError(
                    make_training_error(
                        TrainingErrorCode.INVALID_CONFIG,
                        f"Strategy '{chosen.value}' is incompatible with regression",
                        category=ErrorCategory.VALIDATION,
                    )
                )
            rationale = f"Explicit split strategy '{chosen.value}' configured"
        else:
            if dev_rows <= self._settings.cv_row_threshold:
                n_target = cfg.n_splits or self._settings.default_cv_folds
                if (
                    is_clf
                    and want_stratify
                    and dev_min_class
                    >= min(n_target, self._settings.min_rows_per_class_for_stratified_cv)
                    and dev_min_class >= 2
                ):
                    chosen = SplitStrategyKind.STRATIFIED_KFOLD
                    rationale = (
                        f"dev_rows={dev_rows} <= "
                        f"cv_row_threshold={self._settings.cv_row_threshold} "
                        "and class counts support StratifiedKFold"
                    )
                else:
                    chosen = SplitStrategyKind.KFOLD
                    rationale = (
                        f"dev_rows={dev_rows} <= "
                        f"cv_row_threshold={self._settings.cv_row_threshold}; using KFold"
                    )
            else:
                if is_clf and want_stratify and dev_min_class >= 2:
                    chosen = SplitStrategyKind.STRATIFIED_HOLDOUT
                    rationale = (
                        f"dev_rows={dev_rows} > "
                        f"cv_row_threshold={self._settings.cv_row_threshold}; "
                        "using StratifiedHoldout"
                    )
                else:
                    chosen = SplitStrategyKind.HOLDOUT
                    rationale = (
                        f"dev_rows={dev_rows} > "
                        f"cv_row_threshold={self._settings.cv_row_threshold}; using Holdout"
                    )

        folds: list[tuple[np.ndarray, np.ndarray]] = []
        effective_stratified = False
        n_splits_out = 1

        if chosen in {SplitStrategyKind.KFOLD, SplitStrategyKind.STRATIFIED_KFOLD}:
            req_splits = (
                cfg.n_splits if cfg.n_splits is not None else self._settings.default_cv_folds
            )
            eff_splits = min(req_splits, dev_rows)
            if chosen == SplitStrategyKind.STRATIFIED_KFOLD and dev_min_class < eff_splits:
                if dev_min_class >= 2:
                    eff_splits = dev_min_class
                    warnings.append(
                        f"Reduced StratifiedKFold n_splits to {eff_splits} to match "
                        "minority class count"
                    )
                else:
                    chosen = SplitStrategyKind.KFOLD
                    warnings.append(
                        "Downgraded StratifiedKFold to KFold due to minority class < 2"
                    )
            if eff_splits < 2:
                chosen = SplitStrategyKind.HOLDOUT
                warnings.append("Downgraded KFold to Holdout because effective splits < 2")

        if chosen == SplitStrategyKind.STRATIFIED_KFOLD:
            skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=seed)
            for tr_pos, va_pos in skf.split(dev_idx, y_dev.to_numpy()):
                folds.append((dev_idx[tr_pos], dev_idx[va_pos]))
            effective_stratified = True
            n_splits_out = eff_splits
        elif chosen == SplitStrategyKind.KFOLD:
            kf = KFold(n_splits=eff_splits, shuffle=True, random_state=seed)
            for tr_pos, va_pos in kf.split(dev_idx):
                folds.append((dev_idx[tr_pos], dev_idx[va_pos]))
            effective_stratified = False
            n_splits_out = eff_splits
        elif chosen == SplitStrategyKind.STRATIFIED_HOLDOUT:
            val_rows_est = max(1, int(round(dev_rows * val_size)))
            if is_clf and dev_min_class >= 2 and val_rows_est >= int(y_dev.nunique()):
                tr_idx, va_idx = train_test_split(
                    dev_idx,
                    test_size=val_size,
                    random_state=seed,
                    stratify=y_dev.to_numpy(),
                )
                effective_stratified = True
            else:
                warnings.append(
                    "Downgraded StratifiedHoldout to Holdout due to insufficient class counts"
                )
                chosen = SplitStrategyKind.HOLDOUT
                tr_idx, va_idx = train_test_split(
                    dev_idx,
                    test_size=val_size,
                    random_state=seed,
                )
                effective_stratified = False
            folds.append((np.sort(tr_idx), np.sort(va_idx)))
            n_splits_out = 1
        else:
            tr_idx, va_idx = train_test_split(
                dev_idx,
                test_size=val_size,
                random_state=seed,
            )
            folds.append((np.sort(tr_idx), np.sort(va_idx)))
            effective_stratified = False
            n_splits_out = 1

        dev_sha = _hash_indices(dev_idx)
        test_sha = _hash_indices(test_idx)
        split_id = _compute_split_id(
            dataset_reference=dataset_reference,
            target_column=target_column,
            strategy=chosen,
            n_splits=n_splits_out,
            random_seed=seed,
            total_rows=total_rows,
            dev_indices_sha256=dev_sha,
            test_indices_sha256=test_sha,
        )
        manifest = SplitManifest(
            split_id=split_id,
            strategy=chosen,
            n_splits=n_splits_out,
            random_seed=seed,
            total_rows=total_rows,
            dev_rows=dev_rows,
            final_test_rows=len(test_idx),
            stratified=effective_stratified,
            dev_indices_sha256=dev_sha,
            test_indices_sha256=test_sha,
            selection_rationale=rationale,
            warnings=tuple(warnings),
        )
        return SplitBundle(
            manifest=manifest,
            dataset_reference=dataset_reference,
            _dev_indices=dev_idx,
            _test_indices=test_idx,
            _folds=tuple(folds),
            _allow_final_test_access=allow_final_test_access,
        )
