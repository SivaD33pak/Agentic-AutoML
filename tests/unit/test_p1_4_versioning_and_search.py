"""Tests for P1.4 — Registry versioning, M2 search metadata, and provenance (XIV-68)."""

from __future__ import annotations

import pytest

from agentic_automl.contracts import DatasetReference
from agentic_automl.pipelines import (
    PIPELINE_SCHEMA_VERSION,
    REGISTRY_VERSION,
    ColumnGroupSpec,
    EstimatorSpec,
    PipelineSpecification,
    PipelineTaskType,
    SearchSpaceKind,
    get_default_registry,
)


@pytest.mark.unit
def test_search_metadata_exposure_and_canonical_provenance_stability() -> None:
    reg = get_default_registry()
    assert reg.registry_version == REGISTRY_VERSION

    rf_tunable = reg.get_tunable_parameters("clf_random_forest")
    names = {p.name for p in rf_tunable}
    assert {"n_estimators", "max_depth", "min_samples_leaf", "max_features"} <= names

    n_est_spec = next(p for p in rf_tunable if p.name == "n_estimators")
    assert n_est_spec.search_space is not None
    assert n_est_spec.search_space.kind == SearchSpaceKind.INT_UNIFORM

    dep_versions = reg.dependency_versions()
    assert dep_versions["scikit-learn"] != "unavailable"
    assert dep_versions["numpy"] != "unavailable"
    assert dep_versions["pandas"] != "unavailable"

    spec = PipelineSpecification(
        candidate_id="cand_prov_01",
        dataset_reference=DatasetReference(
            dataset_id="ds_1",
            dataset_version="v1",
            fingerprint_sha256="b" * 64,
            row_count=20,
            column_count=3,
        ),
        target_column="y",
        task_type=PipelineTaskType.REGRESSION,
        columns=ColumnGroupSpec(numerical_columns=("x1", "x2")),
        estimator=EstimatorSpec(component_id="reg_ridge", params={"alpha": 2.5}),
    )
    assert spec.spec_version == PIPELINE_SCHEMA_VERSION
    assert spec.referenced_component_ids() == ("reg_ridge",)
    assert len(spec.config_hash()) == 64
