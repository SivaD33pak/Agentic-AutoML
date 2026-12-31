"""Tests for M4.2 — Prediction Stability & Calibration Diagnostics (XIV-106)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from agentic_automl.evaluation import (
    CalibrationAnalyzer,
    DiagnosticStatus,
    StabilityAnalyzer,
)
from agentic_automl.pipelines import PipelineTaskType


def test_stability_and_calibration_for_binary_multiclass_regression_and_non_proba() -> None:
    rng = np.random.default_rng(7)
    n = 80
    X = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    y_bin = pd.Series((X["x1"] + 0.2 * X["x2"] > 0.0).astype(int))
    y_multi = pd.Series(np.where(X["x1"] < -0.5, 0, np.where(X["x1"] < 0.5, 1, 2)))
    y_reg = pd.Series(2.0 * X["x1"] - X["x2"])

    pipe_bin = Pipeline(
        [("preprocessor", "passthrough"), ("estimator", LogisticRegression(random_state=7))]
    )
    pipe_bin.fit(X, y_bin)

    stab = StabilityAnalyzer().assess(
        fitted_pipeline=pipe_bin,
        X_val=X,
        y_val=y_bin,
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        primary_metric="f1",
    )
    assert stab.status == DiagnosticStatus.PASSED
    assert stab.repeatability_exact_match_rate == 1.0
    assert stab.bootstrap_metric_mean is not None

    cal_bin = CalibrationAnalyzer().assess(
        fitted_pipeline=pipe_bin,
        X_val=X,
        y_val=y_bin,
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        n_bins=5,
    )
    assert cal_bin.applicable is True
    assert cal_bin.brier_score is not None
    assert cal_bin.expected_calibration_error is not None
    assert len(cal_bin.bins) == 5

    # Multiclass calibration works cleanly.
    pipe_multi = Pipeline(
        [("preprocessor", "passthrough"), ("estimator", LogisticRegression(random_state=7))]
    )
    pipe_multi.fit(X, y_multi)
    cal_multi = CalibrationAnalyzer().assess(
        fitted_pipeline=pipe_multi,
        X_val=X,
        y_val=y_multi,
        task_type=PipelineTaskType.MULTICLASS_CLASSIFICATION,
        n_bins=5,
    )
    assert cal_multi.applicable is True
    assert cal_multi.brier_score is not None

    # Regression returns UNSUPPORTED cleanly.
    pipe_reg = Pipeline([("preprocessor", "passthrough"), ("estimator", Ridge(random_state=7))])
    pipe_reg.fit(X, y_reg)
    cal_reg = CalibrationAnalyzer().assess(
        fitted_pipeline=pipe_reg,
        X_val=X,
        y_val=y_reg,
        task_type=PipelineTaskType.REGRESSION,
    )
    assert cal_reg.status == DiagnosticStatus.UNSUPPORTED
    assert cal_reg.applicable is False

    # SVC with probability=False returns UNSUPPORTED cleanly.
    pipe_svc = Pipeline([("preprocessor", "passthrough"), ("estimator", SVC(probability=False))])
    pipe_svc.fit(X, y_bin)
    cal_svc = CalibrationAnalyzer().assess(
        fitted_pipeline=pipe_svc,
        X_val=X,
        y_val=y_bin,
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
    )
    assert cal_svc.status == DiagnosticStatus.UNSUPPORTED
