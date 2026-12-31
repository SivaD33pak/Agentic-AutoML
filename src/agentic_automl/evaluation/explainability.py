"""M4.3 — Class diagnostics and bounded privacy-sanitized SHAP explanations."""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.metrics import precision_recall_fscore_support
from sklearn.pipeline import Pipeline

from agentic_automl.evaluation.reliability_schemas import (
    ClassDiagnosticsReport,
    DiagnosticStatus,
    FeatureAttribution,
    LocalExplanation,
    PerClassMetric,
    ShapExplanationReport,
)
from agentic_automl.evaluation.settings import EvaluationSettings
from agentic_automl.pipelines import PipelineTaskType


class ClassDiagnosticsAnalyzer:
    """Computes class imbalance and per-class precision/recall/F1 diagnostics."""

    def assess(
        self,
        *,
        fitted_pipeline: Pipeline,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        task_type: PipelineTaskType,
    ) -> ClassDiagnosticsReport:
        if task_type == PipelineTaskType.REGRESSION:
            return ClassDiagnosticsReport(
                status=DiagnosticStatus.UNSUPPORTED,
                applicable=False,
                limitations=("Class diagnostics apply only to classification tasks.",),
            )

        y_true = y_val.to_numpy()
        y_pred = np.asarray(fitted_pipeline.predict(X_val.copy(deep=True)))
        labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()), key=lambda v: str(v))
        counts: dict[str, int] = {str(lbl): int(np.sum(y_true == lbl)) for lbl in labels}
        non_zero = [c for c in counts.values() if c > 0]
        imb_ratio = (max(non_zero) / min(non_zero)) if len(non_zero) >= 2 else 1.0

        prec, rec, f1, sup = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, zero_division=0
        )
        per_class = tuple(
            PerClassMetric(
                class_label=str(lbl),
                support=int(s),
                precision=float(p),
                recall=float(r),
                f1=float(f),
            )
            for lbl, p, r, f, s in zip(labels, prec, rec, f1, sup, strict=True)
        )

        warnings: list[str] = []
        if imb_ratio >= 3.0:
            warnings.append(
                f"Notable class imbalance in validation partition (ratio={imb_ratio:.2f}:1)"
            )
        low_sup = [m.class_label for m in per_class if m.support < 5]
        if low_sup:
            warnings.append(f"{len(low_sup)} class(es) have fewer than 5 validation samples")

        return ClassDiagnosticsReport(
            status=DiagnosticStatus.WARNING if warnings else DiagnosticStatus.PASSED,
            applicable=True,
            class_counts=counts,
            imbalance_ratio=float(imb_ratio),
            per_class_metrics=per_class,
            warnings=tuple(warnings),
        )


def _sanitize_feature_label(
    raw_name: str,
    *,
    sensitive_columns: frozenset[str],
    column_aliases: Mapping[str, str],
) -> tuple[str, bool]:
    # Strip sklearn ColumnTransformer prefix like "numerical__" / "categorical__" cleanly.
    base = raw_name
    prefix = ""
    if "__" in raw_name:
        prefix, rest = raw_name.split("__", 1)
        prefix = f"{prefix}__"
        base = rest

    for sens in sensitive_columns:
        if base == sens or base.startswith(f"{sens}_"):
            alias = column_aliases.get(sens, "protected_feature")
            suffix = base[len(sens) :]
            if suffix:
                # Avoid leaking raw sensitive category value in one-hot encoded column name.
                return f"{prefix}{alias}_encoded", True
            return f"{prefix}{alias}", True
    return raw_name, False


def _normalize_shap_array(raw_vals: Any, n_samples: int, n_features: int) -> np.ndarray:
    """Normalize SHAP output across 2D, 3D, or list structures into (n_samples, n_features)."""
    if isinstance(raw_vals, list):
        arrays = [np.asarray(v, dtype=float) for v in raw_vals]
        if len(arrays) == 2 and arrays[1].shape == (n_samples, n_features):
            return arrays[1]
        stacked = np.stack(arrays, axis=-1)
        return np.mean(np.abs(stacked), axis=-1)

    arr = np.asarray(raw_vals, dtype=float)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        if arr.shape[2] == 2:
            return arr[:, :, 1]
        return np.mean(np.abs(arr), axis=2)
    raise ValueError(f"Unexpected SHAP array shape {arr.shape}")


class ShapExplanationEngine:
    """Computes bounded global and local SHAP explanations with strict privacy sanitization."""

    def __init__(self, settings: EvaluationSettings | None = None) -> None:
        self._settings = settings if settings is not None else EvaluationSettings()

    def explain(
        self,
        *,
        fitted_pipeline: Pipeline,
        X_background: pd.DataFrame,
        X_explain: pd.DataFrame,
        task_type: PipelineTaskType,
        max_background_samples: int | None = None,
        max_explain_samples: int | None = None,
        random_seed: int | None = None,
        sensitive_columns: tuple[str, ...] = (),
        column_aliases: Mapping[str, str] | None = None,
    ) -> ShapExplanationReport:
        started = time.monotonic()
        seed = random_seed if random_seed is not None else self._settings.default_random_seed
        rng = np.random.default_rng(seed)

        bg_cap = min(
            len(X_background),
            max_background_samples or self._settings.max_shap_background_samples,
        )
        exp_cap = min(
            len(X_explain),
            max_explain_samples or self._settings.max_shap_explain_samples,
        )
        if bg_cap < 2 or exp_cap < 1:
            return ShapExplanationReport(
                status=DiagnosticStatus.INCONCLUSIVE,
                applicable=False,
                random_seed=seed,
                limitations=("Insufficient background or explanation samples for SHAP.",),
            )

        bg_idx = np.sort(rng.choice(len(X_background), size=bg_cap, replace=False))
        exp_idx = np.sort(rng.choice(len(X_explain), size=exp_cap, replace=False))
        X_bg_df = X_background.iloc[bg_idx].copy(deep=True)
        X_exp_df = X_explain.iloc[exp_idx].copy(deep=True)

        prep = fitted_pipeline.named_steps.get("preprocessor")
        estimator = fitted_pipeline.named_steps.get("estimator")
        if prep is None or prep == "passthrough":
            X_bg_t = X_bg_df.to_numpy(dtype=float)
            X_exp_t = X_exp_df.to_numpy(dtype=float)
            raw_feat_names = list(X_exp_df.columns)
        else:
            X_bg_mat = prep.transform(X_bg_df)
            X_exp_mat = prep.transform(X_exp_df)
            X_bg_t = X_bg_mat.toarray() if hasattr(X_bg_mat, "toarray") else np.asarray(X_bg_mat)
            X_exp_t = (
                X_exp_mat.toarray() if hasattr(X_exp_mat, "toarray") else np.asarray(X_exp_mat)
            )
            if hasattr(prep, "get_feature_names_out"):
                try:
                    raw_feat_names = [str(n) for n in prep.get_feature_names_out()]
                except Exception:
                    raw_feat_names = [f"feature_{i}" for i in range(X_exp_t.shape[1])]
            else:
                raw_feat_names = [f"feature_{i}" for i in range(X_exp_t.shape[1])]

        if len(raw_feat_names) != X_exp_t.shape[1]:
            raw_feat_names = [f"feature_{i}" for i in range(X_exp_t.shape[1])]

        sens_set = frozenset(sensitive_columns)
        aliases = dict(column_aliases or {})
        sanitized_names: list[str] = []
        redacted_flags: list[bool] = []
        for fn in raw_feat_names:
            s_name, was_redacted = _sanitize_feature_label(
                fn, sensitive_columns=sens_set, column_aliases=aliases
            )
            sanitized_names.append(s_name)
            redacted_flags.append(was_redacted)

        est_name = type(estimator).__name__
        explainer_type: str
        shap_arr: np.ndarray | None = None
        base_val_scalar: float | None = None
        warnings: list[str] = []

        def _run_kernel_fallback() -> tuple[str, np.ndarray, float | None]:
            bg_summary = shap.kmeans(X_bg_t, min(10, len(X_bg_t))) if len(X_bg_t) > 10 else X_bg_t
            if task_type != PipelineTaskType.REGRESSION and hasattr(estimator, "predict_proba"):
                pred_fn = lambda arr: estimator.predict_proba(arr)  # noqa: E731
            else:
                pred_fn = lambda arr: estimator.predict(arr)  # noqa: E731
            kexp = shap.KernelExplainer(pred_fn, bg_summary)
            raw_k = kexp.shap_values(
                X_exp_t, nsamples=self._settings.shap_kernel_nsamples, silent=True
            )
            arr_k = _normalize_shap_array(raw_k, X_exp_t.shape[0], X_exp_t.shape[1])
            ev = getattr(kexp, "expected_value", None)
            bv = float(np.mean(ev)) if ev is not None else None
            return "KernelExplainer", arr_k, bv

        try:
            if any(
                tok in est_name
                for tok in ("Forest", "ExtraTrees", "DecisionTree", "HistGradientBoosting")
            ):
                try:
                    texp = shap.TreeExplainer(estimator)
                    raw_t = texp.shap_values(X_exp_t)
                    shap_arr = _normalize_shap_array(raw_t, X_exp_t.shape[0], X_exp_t.shape[1])
                    explainer_type = "TreeExplainer"
                    ev = getattr(texp, "expected_value", None)
                    base_val_scalar = float(np.mean(ev)) if ev is not None else None
                except Exception:
                    warnings.append(
                        f"TreeExplainer unsupported for {est_name}; "
                        "fell back to bounded KernelExplainer"
                    )
                    explainer_type, shap_arr, base_val_scalar = _run_kernel_fallback()
            elif any(
                tok in est_name
                for tok in ("LogisticRegression", "LinearRegression", "Ridge", "Lasso")
            ):
                lexp = shap.LinearExplainer(estimator, X_bg_t)
                raw_l = lexp.shap_values(X_exp_t)
                shap_arr = _normalize_shap_array(raw_l, X_exp_t.shape[0], X_exp_t.shape[1])
                explainer_type = "LinearExplainer"
                ev = getattr(lexp, "expected_value", None)
                base_val_scalar = float(np.mean(ev)) if ev is not None else None
            else:
                explainer_type, shap_arr, base_val_scalar = _run_kernel_fallback()
        except Exception as exc:
            return ShapExplanationReport(
                status=DiagnosticStatus.UNSUPPORTED,
                applicable=False,
                background_sample_count=bg_cap,
                explained_sample_count=exp_cap,
                random_seed=seed,
                duration_seconds=max(0.0, time.monotonic() - started),
                warnings=tuple(warnings),
                limitations=(f"SHAP explanation unavailable ({type(exc).__name__}).",),
            )

        mean_abs = np.mean(np.abs(shap_arr), axis=0)
        order = np.argsort(-mean_abs)
        global_imp = tuple(
            FeatureAttribution(
                feature_name=sanitized_names[int(i)],
                importance_or_value=float(mean_abs[int(i)]),
            )
            for i in order[:25]
        )

        preds = fitted_pipeline.predict(X_exp_df)
        n_local = min(self._settings.max_local_explanations, X_exp_t.shape[0])
        local_list: list[LocalExplanation] = []
        for row_i in range(n_local):
            row_shap = shap_arr[row_i]
            row_order = np.argsort(-np.abs(row_shap))[:10]
            contribs: list[FeatureAttribution] = []
            for f_idx in row_order:
                idx_i = int(f_idx)
                disp = (
                    "[REDACTED]"
                    if redacted_flags[idx_i]
                    else f"{float(X_exp_t[row_i, idx_i]):.4g}"
                )
                contribs.append(
                    FeatureAttribution(
                        feature_name=sanitized_names[idx_i],
                        importance_or_value=float(row_shap[idx_i]),
                        display_value=disp,
                    )
                )
            pred_val = preds[row_i]
            if hasattr(pred_val, "item"):
                pred_val = pred_val.item()
            local_list.append(
                LocalExplanation(
                    sample_index=int(exp_idx[row_i]),
                    base_value=base_val_scalar,
                    prediction=pred_val,
                    top_contributions=tuple(contribs),
                )
            )

        return ShapExplanationReport(
            status=DiagnosticStatus.WARNING if warnings else DiagnosticStatus.PASSED,
            applicable=True,
            explainer_type=explainer_type,
            background_sample_count=bg_cap,
            explained_sample_count=exp_cap,
            global_importance=global_imp,
            local_explanations=tuple(local_list),
            sensitive_columns_redacted=sum(1 for flag in redacted_flags if flag),
            random_seed=seed,
            duration_seconds=max(0.0, time.monotonic() - started),
            warnings=tuple(warnings),
            limitations=(
                f"Bounded to {bg_cap} background and {exp_cap} explained samples; "
                "correlated features affect attributions.",
            ),
        )
