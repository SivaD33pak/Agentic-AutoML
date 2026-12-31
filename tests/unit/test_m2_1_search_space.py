"""Tests for M2.1 — Registry-Driven Search Space & Parameter Validation (XIV-95)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.hpo import HPOError, HPOErrorCode, SearchSpaceManager
from agentic_automl.pipelines import (
    ColumnGroupSpec,
    EstimatorSpec,
    ParameterSearchSpace,
    PipelineSpecification,
    PipelineTaskType,
    PreprocessingSpec,
    SearchSpaceKind,
    StepSpec,
)


def _setup_ctx(ws: ManagedWorkspace, csv_path: Path):
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["f1", "f2", "f3", "target"])
        rng = np.random.default_rng(42)
        for i in range(40):
            w.writerow([float(rng.normal()), float(rng.normal()), float(rng.normal()), i % 2])
    dm = DatasetManager(ws)
    ver = dm.ingest_local_path(csv_path).version_record
    assert ver is not None
    prof = DatasetProfiler().profile_dataset(
        dm, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="target"
    )
    req = build_normalized_request(
        request_id="req_m2_1",
        version_record=ver,
        objective_original="Predict binary target",
        target_column="target",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, prof)
    return ver, prof, task


def test_derive_search_space_from_p1_and_bounded_overrides(
    isolated_workspace: ManagedWorkspace,
    tmp_path: Path,
) -> None:
    ver, prof, task = _setup_ctx(isolated_workspace, tmp_path / "m2_1.csv")
    spec = PipelineSpecification(
        candidate_id="cand_m2_1",
        run_id="run_m2_1",
        dataset_reference=ver.to_f3_reference(),
        target_column="target",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        columns=ColumnGroupSpec(numerical_columns=("f1", "f2", "f3")),
        preprocessing=PreprocessingSpec(
            enabled=True,
            numerical_steps=(StepSpec(component_id="num_imputer_median"),),
            feature_selection=StepSpec(
                component_id="selector_select_k_best",
                params={"k": 2, "score_func": "f_classif"},
            ),
        ),
        estimator=EstimatorSpec(component_id="clf_random_forest"),
    )
    mgr = SearchSpaceManager()
    sp = mgr.derive_search_space(
        spec,
        dataset_profile=prof,
        overrides={
            "estimator.n_estimators": ParameterSearchSpace(
                kind=SearchSpaceKind.INT_UNIFORM, low=20, high=100, step=20
            )
        },
    )
    names = {d.optuna_name for d in sp.dimensions}
    assert "estimator.n_estimators" in names
    assert "estimator.max_depth" in names
    # SelectKBest k upper bound capped cleanly by feature count (3).
    k_dims = [d for d in sp.dimensions if d.optuna_name == "feature_selection.k"]
    assert k_dims and k_dims[0].space.high == 3

    # Reject out-of-range override exceeding P1 max_value.
    with pytest.raises(HPOError) as exc_info:
        mgr.derive_search_space(
            spec,
            dataset_profile=prof,
            overrides={
                "estimator.n_estimators": ParameterSearchSpace(
                    kind=SearchSpaceKind.INT_UNIFORM, low=50, high=9999, step=10
                )
            },
        )
    assert exc_info.value.error_info.code == HPOErrorCode.INVALID_SEARCH_SPACE.value

    # Reject unknown override parameter.
    with pytest.raises(HPOError):
        mgr.derive_search_space(
            spec,
            dataset_profile=prof,
            overrides={
                "estimator.unknown_param": ParameterSearchSpace(
                    kind=SearchSpaceKind.INT_UNIFORM, low=1, high=10
                )
            },
        )

    # Conditional validation rejects l1_ratio > 0 with non-saga solver on logistic regression.
    logreg_spec = spec.model_copy(
        update={
            "preprocessing": PreprocessingSpec(enabled=False),
            "estimator": EstimatorSpec(
                component_id="clf_logistic_regression",
                params={"solver": "lbfgs", "l1_ratio": 0.5},
            ),
        }
    )
    ok, reasons = mgr.validate_trial_spec(logreg_spec, dataset_profile=prof, task_assessment=task)
    assert ok is False
    assert any("saga" in r for r in reasons)
