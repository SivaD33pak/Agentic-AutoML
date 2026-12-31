"""Tests for M4.1 — Controlled Robustness & Perturbation Assessments (XIV-105)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from agentic_automl.evaluation import DiagnosticStatus, RobustnessTester
from agentic_automl.pipelines import PipelineTaskType


def test_robustness_perturbs_copies_only_and_detects_missing_failure() -> None:
    rng = np.random.default_rng(42)
    n = 60
    X = pd.DataFrame(
        {
            "x1": rng.normal(0.0, 2.0, size=n),
            "x2": rng.normal(5.0, 1.0, size=n),
        }
    )
    y = pd.Series((X["x1"] > 0.0).astype(int), name="target")
    X_orig_copy = X.copy(deep=True)

    # Pipeline WITH imputer handles missing-value and Gaussian noise perturbations cleanly.
    num_pipe = Pipeline(
        [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
    )
    prep = ColumnTransformer([("num", num_pipe, ["x1", "x2"])])
    pipe_ok = Pipeline(
        [
            ("preprocessor", prep),
            ("estimator", RandomForestClassifier(n_estimators=15, random_state=42)),
        ]
    )
    pipe_ok.fit(X, y)

    rep_ok = RobustnessTester().assess(
        fitted_pipeline=pipe_ok,
        X_val=X,
        y_val=y,
        numerical_columns=("x1", "x2"),
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        primary_metric="f1",
        max_rows=40,
        random_seed=42,
    )
    assert rep_ok.sample_rows == 40
    assert rep_ok.source_data_unmodified is True
    assert rep_ok.pipeline_unmodified is True
    assert len(rep_ok.outcomes) == 4
    pd.testing.assert_frame_equal(X, X_orig_copy)

    # Pipeline WITHOUT imputer records clean FAILED perturbation outcome without crashing.
    from sklearn.linear_model import LogisticRegression

    pipe_lr = Pipeline(
        [("preprocessor", "passthrough"), ("estimator", LogisticRegression(random_state=42))]
    )
    pipe_lr.fit(X, y)
    rep_fail = RobustnessTester().assess(
        fitted_pipeline=pipe_lr,
        X_val=X,
        y_val=y,
        numerical_columns=("x1", "x2"),
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        primary_metric="f1",
    )
    assert rep_fail.status == DiagnosticStatus.FAILED
    assert any(o.status == DiagnosticStatus.FAILED for o in rep_fail.outcomes)
