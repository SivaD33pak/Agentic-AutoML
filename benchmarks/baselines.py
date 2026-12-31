"""T3.2 — Feasible Conventional Baselines (Dummy, Fixed sklearn Pipeline, and FLAML)."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from importlib import metadata as importlib_metadata
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from agentic_automl.pipelines import PipelineTaskType
from agentic_automl.training import EvaluationService
from benchmarks.protocol import PreparedDataset


@dataclass(frozen=True)
class ComparatorFeasibilityReport:
    """Evidence-based T3.2 feasibility assessment for a conventional AutoML comparator."""

    comparator_name: str
    decision: str
    package_versions: dict[str, str]
    classification_smoke_ok: bool
    regression_smoke_ok: bool
    smoke_duration_seconds: float
    smoke_peak_rss_mb: float | None
    notes: str
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BaselineRunResult:
    """Structured measurement record for a single baseline evaluation on one split."""

    comparator: str
    dataset_name: str
    seed: int
    task_type: str
    primary_metric: str
    primary_score: float | None
    supporting_metrics: dict[str, float | None]
    status: str
    duration_seconds: float
    cpu_seconds: float
    peak_memory_mb: float | None
    budget_seconds: float | None
    comparator_version: str
    error_message: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _peak_rss_mb() -> float | None:
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / (1024 * 1024), 2)
    except Exception:  # noqa: BLE001
        return None


def _cpu_seconds() -> float:
    try:
        import psutil

        t = psutil.Process().cpu_times()
        return float(t.user + t.system)
    except Exception:  # noqa: BLE001
        return float(time.process_time())


def _prepare_flaml_frames(
    X_dev: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Encode non-numeric columns as pandas Categoricals fitted strictly on X_dev."""
    dev = X_dev.copy()
    test = X_test.copy()
    for col in dev.columns:
        if not pd.api.types.is_numeric_dtype(dev[col]) and not pd.api.types.is_bool_dtype(
            dev[col]
        ):
            dev_vals = dev[col].astype("object").where(dev[col].notna(), "__MISSING__").astype(str)
            cats = sorted(dev_vals.unique().tolist())
            if "__UNKNOWN__" not in cats:
                cats.append("__UNKNOWN__")
            cat_dtype = pd.CategoricalDtype(categories=cats, ordered=False)
            dev[col] = pd.Categorical(dev_vals, dtype=cat_dtype)
            test_raw = (
                test[col].astype("object").where(test[col].notna(), "__MISSING__").astype(str)
            )
            test_mapped = test_raw.where(test_raw.isin(set(cats)), "__UNKNOWN__")
            test[col] = pd.Categorical(test_mapped, dtype=cat_dtype)
        elif pd.api.types.is_bool_dtype(dev[col]):
            dev[col] = dev[col].astype("int8")
            test[col] = test[col].astype("int8")
    return dev, test


def _evaluate_predictions_dict(
    *,
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    classes: np.ndarray | None,
    task_type: PipelineTaskType,
    primary_metric: str,
    supporting_metrics: tuple[str, ...],
) -> tuple[float | None, dict[str, float | None]]:
    svc = EvaluationService()
    score_set = svc.evaluate_predictions(
        y_true=y_true,
        y_pred=y_pred,
        y_proba=y_proba,
        y_score=None,
        classes=classes,
        task_type=task_type,
        primary_metric=primary_metric,
    )
    supp = {m: score_set.metrics.get(m) for m in supporting_metrics}
    return score_set.primary_score, supp


def assess_flaml_feasibility(*, time_budget_seconds: float = 3.0) -> ComparatorFeasibilityReport:
    """Assess FLAML installation, CPU runtime, and pandas/sklearn compatibility before use."""
    versions: dict[str, str] = {}
    for pkg in ("flaml", "lightgbm", "xgboost", "scikit-learn", "pandas"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"

    t0 = time.perf_counter()
    try:
        from flaml import AutoML

        rng = np.random.default_rng(42)
        X_clf = pd.DataFrame(
            {
                "n1": rng.normal(size=80),
                "n2": rng.uniform(size=80),
                "c1": ["a" if i % 2 == 0 else "b" for i in range(80)],
            }
        )
        y_clf = pd.Series([1 if (X_clf["n1"].iloc[i] > 0 or i % 5 == 0) else 0 for i in range(80)])
        X_clf_tr, X_clf_te = _prepare_flaml_frames(X_clf.iloc[:60], X_clf.iloc[60:])
        automl_clf = AutoML()
        automl_clf.fit(
            X_clf_tr,
            y_clf.iloc[:60],
            task="classification",
            metric="f1",
            estimator_list=["lgbm", "rf", "xgboost", "extra_tree"],
            time_budget=time_budget_seconds,
            eval_method="cv",
            n_splits=3,
            n_jobs=1,
            seed=42,
            verbose=0,
        )
        clf_preds = automl_clf.predict(X_clf_te)
        clf_ok = len(clf_preds) == 20

        y_reg = pd.Series(2.0 * X_clf["n1"] + rng.normal(0, 0.1, size=80))
        automl_reg = AutoML()
        automl_reg.fit(
            X_clf_tr,
            y_reg.iloc[:60],
            task="regression",
            metric="rmse",
            estimator_list=["lgbm", "rf", "xgboost", "extra_tree"],
            time_budget=time_budget_seconds,
            eval_method="cv",
            n_splits=3,
            n_jobs=1,
            seed=42,
            verbose=0,
        )
        reg_preds = automl_reg.predict(X_clf_te)
        reg_ok = len(reg_preds) == 20

        dur = round(time.perf_counter() - t0, 3)
        return ComparatorFeasibilityReport(
            comparator_name="flaml",
            decision="SELECTED" if (clf_ok and reg_ok) else "REJECTED",
            package_versions=versions,
            classification_smoke_ok=clf_ok,
            regression_smoke_ok=reg_ok,
            smoke_duration_seconds=dur,
            smoke_peak_rss_mb=_peak_rss_mb(),
            notes=(
                "FLAML runs locally on CPU (n_jobs=1) with dev-only Categorical encoding "
                "and zero cloud/GPU dependencies."
            ),
        )
    except Exception as exc:  # noqa: BLE001
        dur = round(time.perf_counter() - t0, 3)
        return ComparatorFeasibilityReport(
            comparator_name="flaml",
            decision="REJECTED",
            package_versions=versions,
            classification_smoke_ok=False,
            regression_smoke_ok=False,
            smoke_duration_seconds=dur,
            smoke_peak_rss_mb=_peak_rss_mb(),
            notes="FLAML failed local CPU smoke verification.",
            error_message=f"{type(exc).__name__}: {exc}",
        )


def run_dummy_baseline(prepared: PreparedDataset, *, seed: int) -> BaselineRunResult:
    """Evaluate DummyClassifier / DummyRegressor on the identical dev/test split."""
    spec = prepared.spec
    df = prepared.frame
    X_dev = df.iloc[prepared.dev_indices].drop(columns=[spec.target_column])
    y_dev = df.iloc[prepared.dev_indices][spec.target_column]
    X_test = df.iloc[prepared.test_indices].drop(columns=[spec.target_column])
    y_test = df.iloc[prepared.test_indices][spec.target_column]

    t0 = time.perf_counter()
    c0 = _cpu_seconds()
    sk_ver = importlib_metadata.version("scikit-learn")
    try:
        if spec.task_type == PipelineTaskType.REGRESSION:
            est = DummyRegressor(strategy="mean")
        else:
            est = DummyClassifier(strategy="most_frequent")
        est.fit(X_dev, y_dev)
        y_pred = est.predict(X_test)
        y_proba = est.predict_proba(X_test) if hasattr(est, "predict_proba") else None
        classes = getattr(est, "classes_", None)
        p_score, supp = _evaluate_predictions_dict(
            y_true=y_test,
            y_pred=y_pred,
            y_proba=y_proba,
            classes=classes,
            task_type=spec.task_type,
            primary_metric=spec.primary_metric,
            supporting_metrics=spec.supporting_metrics,
        )
        return BaselineRunResult(
            comparator="dummy",
            dataset_name=spec.name,
            seed=seed,
            task_type=spec.task_type.value,
            primary_metric=spec.primary_metric,
            primary_score=p_score,
            supporting_metrics=supp,
            status="completed",
            duration_seconds=round(time.perf_counter() - t0, 4),
            cpu_seconds=round(max(0.0, _cpu_seconds() - c0), 4),
            peak_memory_mb=_peak_rss_mb(),
            budget_seconds=None,
            comparator_version=f"sklearn=={sk_ver}",
            notes=(
                "DummyRegressor(mean)"
                if spec.task_type == PipelineTaskType.REGRESSION
                else "DummyClassifier(most_frequent)"
            ),
        )
    except Exception as exc:  # noqa: BLE001
        return BaselineRunResult(
            comparator="dummy",
            dataset_name=spec.name,
            seed=seed,
            task_type=spec.task_type.value,
            primary_metric=spec.primary_metric,
            primary_score=None,
            supporting_metrics={},
            status="failed",
            duration_seconds=round(time.perf_counter() - t0, 4),
            cpu_seconds=round(max(0.0, _cpu_seconds() - c0), 4),
            peak_memory_mb=_peak_rss_mb(),
            budget_seconds=None,
            comparator_version=f"sklearn=={sk_ver}",
            error_message=f"{type(exc).__name__}: {exc}",
        )


def run_fixed_sklearn_baseline(prepared: PreparedDataset, *, seed: int) -> BaselineRunResult:
    """Evaluate a leakage-safe fixed ColumnTransformer + RandomForest baseline."""
    spec = prepared.spec
    df = prepared.frame
    X_dev = df.iloc[prepared.dev_indices].drop(columns=[spec.target_column])
    y_dev = df.iloc[prepared.dev_indices][spec.target_column]
    X_test = df.iloc[prepared.test_indices].drop(columns=[spec.target_column])
    y_test = df.iloc[prepared.test_indices][spec.target_column]

    t0 = time.perf_counter()
    c0 = _cpu_seconds()
    sk_ver = importlib_metadata.version("scikit-learn")
    try:
        num_cols = [
            c
            for c in X_dev.columns
            if pd.api.types.is_numeric_dtype(X_dev[c]) or pd.api.types.is_bool_dtype(X_dev[c])
        ]
        cat_cols = [c for c in X_dev.columns if c not in num_cols]
        transformers: list[tuple[str, Any, list[str]]] = []
        if num_cols:
            transformers.append(
                (
                    "num",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    num_cols,
                )
            )
        if cat_cols:
            transformers.append(
                (
                    "cat",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            (
                                "encoder",
                                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                            ),
                        ]
                    ),
                    cat_cols,
                )
            )
        prep = ColumnTransformer(transformers=transformers, remainder="drop")
        if spec.task_type == PipelineTaskType.REGRESSION:
            est = RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=1)
        else:
            est = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)
        pipe = Pipeline([("prep", prep), ("est", est)])
        pipe.fit(X_dev, y_dev)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test) if hasattr(pipe, "predict_proba") else None
        classes = getattr(pipe, "classes_", None)
        p_score, supp = _evaluate_predictions_dict(
            y_true=y_test,
            y_pred=y_pred,
            y_proba=y_proba,
            classes=classes,
            task_type=spec.task_type,
            primary_metric=spec.primary_metric,
            supporting_metrics=spec.supporting_metrics,
        )
        return BaselineRunResult(
            comparator="fixed_sklearn",
            dataset_name=spec.name,
            seed=seed,
            task_type=spec.task_type.value,
            primary_metric=spec.primary_metric,
            primary_score=p_score,
            supporting_metrics=supp,
            status="completed",
            duration_seconds=round(time.perf_counter() - t0, 4),
            cpu_seconds=round(max(0.0, _cpu_seconds() - c0), 4),
            peak_memory_mb=_peak_rss_mb(),
            budget_seconds=None,
            comparator_version=f"sklearn=={sk_ver}",
            notes="Fixed ColumnTransformer(median+StandardScaler / most_freq+OneHot) + RF(100)",
        )
    except Exception as exc:  # noqa: BLE001
        return BaselineRunResult(
            comparator="fixed_sklearn",
            dataset_name=spec.name,
            seed=seed,
            task_type=spec.task_type.value,
            primary_metric=spec.primary_metric,
            primary_score=None,
            supporting_metrics={},
            status="failed",
            duration_seconds=round(time.perf_counter() - t0, 4),
            cpu_seconds=round(max(0.0, _cpu_seconds() - c0), 4),
            peak_memory_mb=_peak_rss_mb(),
            budget_seconds=None,
            comparator_version=f"sklearn=={sk_ver}",
            error_message=f"{type(exc).__name__}: {exc}",
        )


def run_flaml_baseline(
    prepared: PreparedDataset,
    *,
    seed: int,
    time_budget_seconds: float = 20.0,
) -> BaselineRunResult:
    """Evaluate FLAML AutoML strictly on dev folds and score once on untouched test split."""
    spec = prepared.spec
    df = prepared.frame
    X_dev_raw = df.iloc[prepared.dev_indices].drop(columns=[spec.target_column])
    y_dev = df.iloc[prepared.dev_indices][spec.target_column]
    X_test_raw = df.iloc[prepared.test_indices].drop(columns=[spec.target_column])
    y_test = df.iloc[prepared.test_indices][spec.target_column]

    t0 = time.perf_counter()
    c0 = _cpu_seconds()
    flaml_ver = importlib_metadata.version("flaml")
    try:
        from flaml import AutoML

        X_dev, X_test = _prepare_flaml_frames(X_dev_raw, X_test_raw)
        flaml_task = (
            "regression"
            if spec.task_type == PipelineTaskType.REGRESSION
            else "classification"
        )
        flaml_metric_map = {
            "f1": "f1",
            "f1_macro": "macro_f1",
            "roc_auc": "roc_auc",
            "rmse": "rmse",
        }
        flaml_metric = flaml_metric_map.get(spec.primary_metric, spec.primary_metric)

        automl = AutoML()
        automl.fit(
            X_dev,
            y_dev,
            task=flaml_task,
            metric=flaml_metric,
            estimator_list=["lgbm", "rf", "xgboost", "extra_tree"],
            time_budget=time_budget_seconds,
            eval_method="cv",
            n_splits=3,
            n_jobs=1,
            seed=seed,
            verbose=0,
        )
        y_pred = automl.predict(X_test)
        y_proba = (
            automl.predict_proba(X_test)
            if spec.task_type != PipelineTaskType.REGRESSION and hasattr(automl, "predict_proba")
            else None
        )
        classes = getattr(automl, "classes_", None)
        p_score, supp = _evaluate_predictions_dict(
            y_true=y_test,
            y_pred=y_pred,
            y_proba=y_proba,
            classes=classes,
            task_type=spec.task_type,
            primary_metric=spec.primary_metric,
            supporting_metrics=spec.supporting_metrics,
        )
        best_est = getattr(automl, "best_estimator", "unknown")
        return BaselineRunResult(
            comparator="flaml",
            dataset_name=spec.name,
            seed=seed,
            task_type=spec.task_type.value,
            primary_metric=spec.primary_metric,
            primary_score=p_score,
            supporting_metrics=supp,
            status="completed",
            duration_seconds=round(time.perf_counter() - t0, 4),
            cpu_seconds=round(max(0.0, _cpu_seconds() - c0), 4),
            peak_memory_mb=_peak_rss_mb(),
            budget_seconds=time_budget_seconds,
            comparator_version=f"flaml=={flaml_ver}",
            notes=f"best_estimator={best_est}, eval_method=cv(3)",
        )
    except Exception as exc:  # noqa: BLE001
        return BaselineRunResult(
            comparator="flaml",
            dataset_name=spec.name,
            seed=seed,
            task_type=spec.task_type.value,
            primary_metric=spec.primary_metric,
            primary_score=None,
            supporting_metrics={},
            status="failed",
            duration_seconds=round(time.perf_counter() - t0, 4),
            cpu_seconds=round(max(0.0, _cpu_seconds() - c0), 4),
            peak_memory_mb=_peak_rss_mb(),
            budget_seconds=time_budget_seconds,
            comparator_version=f"flaml=={flaml_ver}",
            error_message=f"{type(exc).__name__}: {exc}",
        )
