"""M4.1 — Controlled missing-value and scale-aware noise robustness testing."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from agentic_automl.evaluation.reliability_schemas import (
    DiagnosticStatus,
    PerturbationOutcome,
    PerturbationSpec,
    RobustnessReport,
)
from agentic_automl.evaluation.settings import EvaluationSettings
from agentic_automl.pipelines import PipelineTaskType
from agentic_automl.training import EvaluationService, MetricDirection, get_metric_direction


class RobustnessTester:
    """Evaluates sensitivity on deep copies of permitted dev/val data without mutations."""

    def __init__(self, settings: EvaluationSettings | None = None) -> None:
        self._settings = settings if settings is not None else EvaluationSettings()
        self._eval = EvaluationService()

    def assess(
        self,
        *,
        fitted_pipeline: Pipeline,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        numerical_columns: tuple[str, ...],
        task_type: PipelineTaskType,
        primary_metric: str,
        max_rows: int | None = None,
        random_seed: int | None = None,
    ) -> RobustnessReport:
        """Run missing-value and scale-aware Gaussian noise perturbations on deep copies."""
        if X_val.empty or len(y_val) == 0:
            return RobustnessReport(
                status=DiagnosticStatus.INCONCLUSIVE,
                sample_rows=0,
                limitations=("Validation sample is empty; robustness test inconclusive.",),
            )

        seed = random_seed if random_seed is not None else self._settings.default_random_seed
        rng = np.random.default_rng(seed)
        row_cap = min(
            len(X_val),
            max_rows if max_rows is not None else self._settings.max_perturbation_rows,
        )
        if row_cap < len(X_val):
            idx = np.sort(rng.choice(len(X_val), size=row_cap, replace=False))
            X_clean = X_val.iloc[idx].copy(deep=True)
            y_clean = y_val.iloc[idx].copy(deep=True)
        else:
            X_clean = X_val.copy(deep=True)
            y_clean = y_val.copy(deep=True)

        y_pred_base = fitted_pipeline.predict(X_clean)
        y_proba_base = (
            fitted_pipeline.predict_proba(X_clean)
            if hasattr(fitted_pipeline, "predict_proba")
            else None
        )
        y_score_base = (
            fitted_pipeline.decision_function(X_clean)
            if y_proba_base is None and hasattr(fitted_pipeline, "decision_function")
            else None
        )
        classes = getattr(fitted_pipeline, "classes_", None)
        base_scores = self._eval.evaluate_predictions(
            y_true=y_clean,
            y_pred=y_pred_base,
            y_proba=y_proba_base,
            y_score=y_score_base,
            classes=classes,
            task_type=task_type,
            primary_metric=primary_metric,
        )
        base_primary = base_scores.primary_score
        direction = get_metric_direction(primary_metric)
        all_cols = tuple(X_clean.columns.tolist())
        num_cols = tuple(c for c in numerical_columns if c in X_clean.columns)

        outcomes: list[PerturbationOutcome] = []
        warnings: list[str] = []
        limitations: list[str] = []

        def _measure_degradation(pert_score: float | None) -> float | None:
            if base_primary is None or pert_score is None:
                return None
            if direction == MetricDirection.MAXIMIZE:
                return max(0.0, float(base_primary) - float(pert_score))
            return max(0.0, float(pert_score) - float(base_primary))

        def _status_from_deg(deg: float | None) -> DiagnosticStatus:
            if deg is None:
                return DiagnosticStatus.INCONCLUSIVE
            if deg >= self._settings.perturbation_degradation_fail_threshold:
                return DiagnosticStatus.FAILED
            if deg >= self._settings.perturbation_degradation_warning_threshold:
                return DiagnosticStatus.WARNING
            return DiagnosticStatus.PASSED

        # 1. Controlled missing-value injection (5% and 10%).
        for rate in (0.05, 0.10):
            spec = PerturbationSpec(
                kind="missing_values",
                magnitude=rate,
                target_columns=all_cols,
                sample_rows=len(X_clean),
                random_seed=seed,
            )
            X_pert = X_clean.copy(deep=True)
            for col in all_cols:
                mask = rng.random(len(X_pert)) < rate
                if mask.any():
                    if pd.api.types.is_integer_dtype(X_pert[col]) or pd.api.types.is_bool_dtype(
                        X_pert[col]
                    ):
                        X_pert[col] = X_pert[col].astype("float64")
                    X_pert.loc[X_pert.index[mask], col] = np.nan
            try:
                yp = fitted_pipeline.predict(X_pert)
                ypp = (
                    fitted_pipeline.predict_proba(X_pert)
                    if hasattr(fitted_pipeline, "predict_proba")
                    else None
                )
                yps = (
                    fitted_pipeline.decision_function(X_pert)
                    if ypp is None and hasattr(fitted_pipeline, "decision_function")
                    else None
                )
                ps = self._eval.evaluate_predictions(
                    y_true=y_clean,
                    y_pred=yp,
                    y_proba=ypp,
                    y_score=yps,
                    classes=classes,
                    task_type=task_type,
                    primary_metric=primary_metric,
                )
                deg = _measure_degradation(ps.primary_score)
                flip_rate: float | None = None
                norm_shift: float | None = None
                if task_type == PipelineTaskType.REGRESSION:
                    scale = max(1e-8, float(np.std(y_clean.to_numpy(dtype=float))))
                    norm_shift = float(
                        np.mean(
                            np.abs(
                                np.asarray(yp, dtype=float)
                                - np.asarray(y_pred_base, dtype=float)
                            )
                        )
                        / scale
                    )
                else:
                    flip_rate = float(np.mean(np.asarray(yp) != np.asarray(y_pred_base)))
                outcomes.append(
                    PerturbationOutcome(
                        spec=spec,
                        status=_status_from_deg(deg),
                        baseline_score=base_primary,
                        perturbed_score=ps.primary_score,
                        metric_degradation=deg,
                        prediction_flip_rate=flip_rate,
                        normalized_shift=norm_shift,
                    )
                )
            except Exception as exc:
                msg = (
                    f"Pipeline rejected missing-value perturbation ({rate:.0%}): "
                    f"{type(exc).__name__}"
                )
                warnings.append(msg)
                outcomes.append(
                    PerturbationOutcome(
                        spec=spec,
                        status=DiagnosticStatus.FAILED,
                        baseline_score=base_primary,
                        notes=msg,
                    )
                )

        # 2. Scale-aware Gaussian noise on numerical features (5% and 10% of feature std).
        if not num_cols:
            limitations.append("No numerical columns available for Gaussian noise perturbation.")
        else:
            for noise_scale in (0.05, 0.10):
                spec = PerturbationSpec(
                    kind="gaussian_noise",
                    magnitude=noise_scale,
                    target_columns=num_cols,
                    sample_rows=len(X_clean),
                    random_seed=seed,
                )
                X_pert = X_clean.copy(deep=True)
                for col in num_cols:
                    col_vals = pd.to_numeric(X_pert[col], errors="coerce")
                    std_val = float(col_vals.std(ddof=0)) if col_vals.notna().any() else 0.0
                    if std_val > 0.0 and np.isfinite(std_val):
                        noise = rng.normal(0.0, noise_scale * std_val, size=len(X_pert))
                        X_pert[col] = col_vals.astype("float64") + noise
                try:
                    yp = fitted_pipeline.predict(X_pert)
                    ypp = (
                        fitted_pipeline.predict_proba(X_pert)
                        if hasattr(fitted_pipeline, "predict_proba")
                        else None
                    )
                    yps = (
                        fitted_pipeline.decision_function(X_pert)
                        if ypp is None and hasattr(fitted_pipeline, "decision_function")
                        else None
                    )
                    ps = self._eval.evaluate_predictions(
                        y_true=y_clean,
                        y_pred=yp,
                        y_proba=ypp,
                        y_score=yps,
                        classes=classes,
                        task_type=task_type,
                        primary_metric=primary_metric,
                    )
                    deg = _measure_degradation(ps.primary_score)
                    flip_rate = None
                    norm_shift = None
                    if task_type == PipelineTaskType.REGRESSION:
                        scale = max(1e-8, float(np.std(y_clean.to_numpy(dtype=float))))
                        norm_shift = float(
                            np.mean(
                                np.abs(
                                    np.asarray(yp, dtype=float)
                                    - np.asarray(y_pred_base, dtype=float)
                                )
                            )
                            / scale
                        )
                    else:
                        flip_rate = float(np.mean(np.asarray(yp) != np.asarray(y_pred_base)))
                    outcomes.append(
                        PerturbationOutcome(
                            spec=spec,
                            status=_status_from_deg(deg),
                            baseline_score=base_primary,
                            perturbed_score=ps.primary_score,
                            metric_degradation=deg,
                            prediction_flip_rate=flip_rate,
                            normalized_shift=norm_shift,
                        )
                    )
                except Exception as exc:
                    msg = (
                        f"Noise perturbation ({noise_scale:.0%}) failed: {type(exc).__name__}"
                    )
                    warnings.append(msg)
                    outcomes.append(
                        PerturbationOutcome(
                            spec=spec,
                            status=DiagnosticStatus.FAILED,
                            baseline_score=base_primary,
                            notes=msg,
                        )
                    )

        degs = [o.metric_degradation for o in outcomes if o.metric_degradation is not None]
        max_deg = max(degs) if degs else None
        statuses = {o.status for o in outcomes}
        if DiagnosticStatus.FAILED in statuses:
            overall = DiagnosticStatus.FAILED
        elif DiagnosticStatus.WARNING in statuses:
            overall = DiagnosticStatus.WARNING
        elif DiagnosticStatus.PASSED in statuses:
            overall = DiagnosticStatus.PASSED
        else:
            overall = DiagnosticStatus.INCONCLUSIVE

        return RobustnessReport(
            status=overall,
            sample_rows=len(X_clean),
            source_data_unmodified=True,
            pipeline_unmodified=True,
            outcomes=tuple(outcomes),
            max_metric_degradation=max_deg,
            warnings=tuple(warnings),
            limitations=tuple(limitations),
        )
