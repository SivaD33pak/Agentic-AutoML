"""Tests for M4.3 — Class Diagnostics & Privacy-Sanitized SHAP Explanations (XIV-107)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from agentic_automl.evaluation import (
    ClassDiagnosticsAnalyzer,
    DiagnosticStatus,
    ShapExplanationEngine,
)
from agentic_automl.pipelines import PipelineTaskType


def test_class_diagnostics_and_imbalance_warning() -> None:
    rng = np.random.default_rng(13)
    n = 60
    X = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    y_imb = pd.Series([1 if i < 10 else 0 for i in range(n)])
    pipe = Pipeline(
        [("preprocessor", "passthrough"), ("estimator", LogisticRegression(random_state=13))]
    )
    pipe.fit(X, y_imb)

    rep = ClassDiagnosticsAnalyzer().assess(
        fitted_pipeline=pipe,
        X_val=X,
        y_val=y_imb,
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
    )
    assert rep.applicable is True
    assert rep.imbalance_ratio == 5.0
    assert rep.status == DiagnosticStatus.WARNING
    assert len(rep.per_class_metrics) == 2

    reg_rep = ClassDiagnosticsAnalyzer().assess(
        fitted_pipeline=pipe,
        X_val=X,
        y_val=y_imb,
        task_type=PipelineTaskType.REGRESSION,
    )
    assert reg_rep.status == DiagnosticStatus.UNSUPPORTED


def test_shap_for_tree_linear_kernel_and_privacy_sanitization() -> None:
    rng = np.random.default_rng(29)
    n = 40
    X = pd.DataFrame(
        {
            "income": rng.normal(50.0, 10.0, size=n),
            "ssn_secret": rng.normal(1.0, 0.2, size=n),
            "tier": ["gold" if i % 2 == 0 else "silver" for i in range(n)],
        }
    )
    y_clf = pd.Series((X["income"] > 50.0).astype(int))
    y_reg = pd.Series(2.0 * X["income"] + 3.0)

    # 1. TreeExplainer + privacy sanitization on sensitive column name & values.
    prep = ColumnTransformer(
        [
            ("numerical", StandardScaler(), ["income", "ssn_secret"]),
            ("categorical", OneHotEncoder(sparse_output=False), ["tier"]),
        ]
    )
    rf_pipe = Pipeline(
        [
            ("preprocessor", prep),
            ("estimator", RandomForestClassifier(n_estimators=10, random_state=29)),
        ]
    )
    rf_pipe.fit(X, y_clf)
    shap_engine = ShapExplanationEngine()
    rep_rf = shap_engine.explain(
        fitted_pipeline=rf_pipe,
        X_background=X,
        X_explain=X.iloc[:10],
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        max_background_samples=15,
        max_explain_samples=10,
        sensitive_columns=("ssn_secret",),
        column_aliases={"ssn_secret": "COL_SENSITIVE_01"},
    )
    assert rep_rf.applicable is True
    assert rep_rf.explainer_type == "TreeExplainer"
    assert rep_rf.sensitive_columns_redacted >= 1
    feat_names = [f.feature_name for f in rep_rf.global_importance]
    assert all("ssn_secret" not in name for name in feat_names)
    assert any("COL_SENSITIVE_01" in name for name in feat_names)
    assert "not proof of causality" in rep_rf.caveat.lower()
    # Local explanations must redact sensitive column display_value.
    local_attrs = [c for loc in rep_rf.local_explanations for c in loc.top_contributions]
    assert any(
        "COL_SENSITIVE_01" in c.feature_name and c.display_value == "[REDACTED]"
        for c in local_attrs
    )

    # 2. LinearExplainer on regression Ridge pipeline.
    X_num = X[["income", "ssn_secret"]]
    ridge_pipe = Pipeline([("preprocessor", "passthrough"), ("estimator", Ridge(random_state=29))])
    ridge_pipe.fit(X_num, y_reg)
    rep_lin = shap_engine.explain(
        fitted_pipeline=ridge_pipe,
        X_background=X_num,
        X_explain=X_num.iloc[:8],
        task_type=PipelineTaskType.REGRESSION,
        max_background_samples=15,
        max_explain_samples=8,
    )
    assert rep_lin.applicable is True
    assert rep_lin.explainer_type == "LinearExplainer"

    # 3. KernelExplainer fallback on KNN pipeline.
    knn_pipe = Pipeline(
        [("preprocessor", "passthrough"), ("estimator", KNeighborsClassifier(n_neighbors=3))]
    )
    knn_pipe.fit(X_num, y_clf)
    rep_knn = shap_engine.explain(
        fitted_pipeline=knn_pipe,
        X_background=X_num,
        X_explain=X_num.iloc[:4],
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        max_background_samples=8,
        max_explain_samples=4,
    )
    assert rep_knn.applicable is True
    assert rep_knn.explainer_type == "KernelExplainer"
