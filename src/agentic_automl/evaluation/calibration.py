"""M4.2 — Prediction repeatability, bootstrap stability, and calibration diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline

from agentic_automl.evaluation.reliability_schemas import (
    CalibrationBin,
    CalibrationReport,
    DiagnosticStatus,
    StabilityReport,
)
from agentic_automl.evaluation.settings import EvaluationSettings
from agentic_automl.pipelines import PipelineTaskType
from agentic_automl.training import EvaluationService


class StabilityAnalyzer:
    """Checks prediction determinism and bounded bootstrap score variability."""

    def __init__(self, settings: EvaluationSettings | None = None) -> None:
        self._settings = settings if settings is not None else EvaluationSettings()
        self._eval = EvaluationService()

    def assess(
        self,
        *,
        fitted_pipeline: Pipeline,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        task_type: PipelineTaskType,
        primary_metric: str,
        random_seed: int | None = None,
    ) -> StabilityReport:
        seed = random_seed if random_seed is not None else self._settings.default_random_seed
        if len(X_val) < 4:
            return StabilityReport(
                status=DiagnosticStatus.INCONCLUSIVE,
                sample_rows=len(X_val),
                random_seed=seed,
                limitations=("Insufficient validation rows (<4) for bootstrap stability.",),
            )

        X_copy = X_val.copy(deep=True)
        y_pred_1 = np.asarray(fitted_pipeline.predict(X_copy))
        y_pred_2 = np.asarray(fitted_pipeline.predict(X_copy))
        repeat_rate = float(np.mean(y_pred_1 == y_pred_2))

        y_proba = None
        if hasattr(fitted_pipeline, "predict_proba"):
            try:
                y_proba = fitted_pipeline.predict_proba(X_copy)
            except (AttributeError, NotImplementedError):
                y_proba = None
        y_score = None
        if y_proba is None and hasattr(fitted_pipeline, "decision_function"):
            try:
                y_score = fitted_pipeline.decision_function(X_copy)
            except (AttributeError, NotImplementedError):
                y_score = None
        classes = getattr(fitted_pipeline, "classes_", None)

        rng = np.random.default_rng(seed)
        n_rows = len(y_val)
        y_arr = y_val.to_numpy()
        boot_scores: list[float] = []
        n_boot = self._settings.bootstrap_resamples
        for _ in range(n_boot):
            idx = rng.integers(0, n_rows, size=n_rows)
            yt_b = y_arr[idx]
            if task_type != PipelineTaskType.REGRESSION and len(np.unique(yt_b)) < 2:
                continue
            try:
                sc = self._eval.evaluate_predictions(
                    y_true=yt_b,
                    y_pred=y_pred_1[idx],
                    y_proba=y_proba[idx] if y_proba is not None else None,
                    y_score=y_score[idx] if y_score is not None else None,
                    classes=classes,
                    task_type=task_type,
                    primary_metric=primary_metric,
                )
                if sc.primary_score is not None:
                    boot_scores.append(sc.primary_score)
            except Exception:
                continue

        warnings: list[str] = []
        if repeat_rate < 1.0:
            warnings.append(
                f"Non-deterministic repeated predictions detected (match_rate={repeat_rate:.4f})"
            )

        if not boot_scores:
            return StabilityReport(
                status=DiagnosticStatus.INCONCLUSIVE,
                repeatability_exact_match_rate=repeat_rate,
                bootstrap_resamples=n_boot,
                sample_rows=n_rows,
                random_seed=seed,
                warnings=tuple(warnings),
                limitations=(
                    "Bootstrap stability resamples did not yield valid metric estimates.",
                ),
            )

        mean_val = float(np.mean(boot_scores))
        std_val = float(np.std(boot_scores))
        ci_low = float(np.percentile(boot_scores, 2.5))
        ci_high = float(np.percentile(boot_scores, 97.5))
        status = DiagnosticStatus.WARNING if repeat_rate < 1.0 else DiagnosticStatus.PASSED
        return StabilityReport(
            status=status,
            repeatability_exact_match_rate=repeat_rate,
            bootstrap_resamples=len(boot_scores),
            bootstrap_metric_mean=mean_val,
            bootstrap_metric_std=std_val,
            bootstrap_ci_low=ci_low,
            bootstrap_ci_high=ci_high,
            sample_rows=n_rows,
            random_seed=seed,
            warnings=tuple(warnings),
        )


class CalibrationAnalyzer:
    """Computes reliability diagrams, Brier score, and ECE where supported."""

    def __init__(self, settings: EvaluationSettings | None = None) -> None:
        self._settings = settings if settings is not None else EvaluationSettings()

    def assess(
        self,
        *,
        fitted_pipeline: Pipeline,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        task_type: PipelineTaskType,
        n_bins: int | None = None,
    ) -> CalibrationReport:
        bins_count = n_bins if n_bins is not None else self._settings.calibration_n_bins
        if task_type == PipelineTaskType.REGRESSION:
            return CalibrationReport(
                status=DiagnosticStatus.UNSUPPORTED,
                applicable=False,
                n_bins=bins_count,
                sample_rows=len(X_val),
                reason="Probability calibration diagnostics are not applicable to regression tasks",
                limitations=("Calibration requires classification predicted probabilities.",),
            )

        if not hasattr(fitted_pipeline, "predict_proba"):
            return CalibrationReport(
                status=DiagnosticStatus.UNSUPPORTED,
                applicable=False,
                n_bins=bins_count,
                sample_rows=len(X_val),
                reason="Estimator does not expose predict_proba",
                limitations=("Calibration requires predict_proba outputs.",),
            )

        try:
            y_proba = np.asarray(fitted_pipeline.predict_proba(X_val.copy(deep=True)), dtype=float)
        except Exception as exc:
            return CalibrationReport(
                status=DiagnosticStatus.UNSUPPORTED,
                applicable=False,
                n_bins=bins_count,
                sample_rows=len(X_val),
                reason=f"predict_proba unavailable at runtime ({type(exc).__name__})",
                limitations=("Calibration skipped because predict_proba failed.",),
            )

        classes = np.asarray(getattr(fitted_pipeline, "classes_", []))
        y_arr = y_val.to_numpy()
        n_rows = len(y_arr)
        if n_rows == 0 or y_proba.ndim != 2:
            return CalibrationReport(
                status=DiagnosticStatus.INCONCLUSIVE,
                applicable=True,
                n_bins=bins_count,
                sample_rows=n_rows,
                reason="Insufficient calibration sample or unexpected probability shape",
            )

        if task_type == PipelineTaskType.BINARY_CLASSIFICATION and y_proba.shape[1] == 2:
            pos_label = classes[1] if len(classes) >= 2 else 1
            y_bin = (y_arr == pos_label).astype(int)
            conf = y_proba[:, 1]
            acc_vec = y_bin.astype(float)
            brier = float(brier_score_loss(y_bin, conf))
        else:
            # Multiclass: top-class confidence reliability + multiclass Brier score.
            class_to_idx = {c: idx for idx, c in enumerate(classes.tolist())}
            y_onehot = np.zeros_like(y_proba, dtype=float)
            for row_i, lbl in enumerate(y_arr):
                if lbl in class_to_idx:
                    y_onehot[row_i, class_to_idx[lbl]] = 1.0
            brier = float(np.mean(np.sum((y_proba - y_onehot) ** 2, axis=1)))
            top_idx = np.argmax(y_proba, axis=1)
            conf = y_proba[np.arange(n_rows), top_idx]
            pred_labels = classes[top_idx] if len(classes) == y_proba.shape[1] else top_idx
            acc_vec = (pred_labels == y_arr).astype(float)

        edges = np.linspace(0.0, 1.0, bins_count + 1)
        bins_out: list[CalibrationBin] = []
        ece = 0.0
        for b_idx in range(bins_count):
            lo = float(edges[b_idx])
            hi = float(edges[b_idx + 1])
            if b_idx == bins_count - 1:
                mask = (conf >= lo) & (conf <= hi)
            else:
                mask = (conf >= lo) & (conf < hi)
            cnt = int(np.sum(mask))
            if cnt > 0:
                mean_conf = float(np.mean(conf[mask]))
                emp_acc = float(np.mean(acc_vec[mask]))
                ece += (cnt / n_rows) * abs(emp_acc - mean_conf)
            else:
                mean_conf = None
                emp_acc = None
            bins_out.append(
                CalibrationBin(
                    bin_index=b_idx,
                    bin_lower=lo,
                    bin_upper=hi,
                    count=cnt,
                    mean_confidence=mean_conf,
                    empirical_accuracy=emp_acc,
                )
            )

        warnings: list[str] = []
        if ece >= self._settings.ece_warning_threshold:
            status = DiagnosticStatus.WARNING
            warnings.append(
                f"Expected Calibration Error (ECE={ece:.4f}) >= "
                f"{self._settings.ece_warning_threshold}"
            )
        else:
            status = DiagnosticStatus.PASSED

        return CalibrationReport(
            status=status,
            applicable=True,
            n_bins=bins_count,
            brier_score=brier,
            expected_calibration_error=min(1.0, max(0.0, float(ece))),
            bins=tuple(bins_out),
            sample_rows=n_rows,
            warnings=tuple(warnings),
            limitations=(
                "Calibration curves depend on validation sample size and uniform bin counts.",
            ),
        )
