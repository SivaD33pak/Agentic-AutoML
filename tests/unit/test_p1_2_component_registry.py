"""Tests for P1.2 — Curated allowlisted component registry and metadata (XIV-66)."""

from __future__ import annotations

import pytest

from agentic_automl.pipelines import (
    ComponentRole,
    PipelineError,
    PipelineErrorCode,
    PipelineTaskType,
    get_default_registry,
)


@pytest.mark.unit
def test_default_registry_contains_all_28_mvp_components_and_instantiates_cleanly() -> None:
    registry = get_default_registry()
    all_components = registry.list_all()
    assert len(all_components) == 28

    clf_ests = registry.list_estimators(PipelineTaskType.BINARY_CLASSIFICATION)
    reg_ests = registry.list_estimators(PipelineTaskType.REGRESSION)
    assert len(clf_ests) == 7
    assert len(reg_ests) == 9
    assert len(registry.list_by_role(ComponentRole.NUMERICAL_IMPUTER)) == 3
    assert len(registry.list_by_role(ComponentRole.CATEGORICAL_IMPUTER)) == 2
    assert len(registry.list_by_role(ComponentRole.ENCODER)) == 2
    assert len(registry.list_by_role(ComponentRole.SCALER)) == 3
    assert len(registry.list_by_role(ComponentRole.FEATURE_SELECTOR)) == 2

    # Every component must instantiate cleanly with valid params and zero warnings/errors.
    for meta in all_components:
        ok, version = registry.check_dependency_available(meta.component_id)
        assert ok is True
        assert version is not None
        params = (
            {"categories": [["a", "b"]]}
            if meta.component_id == "encoder_ordinal"
            else {}
        )
        instance, applied = registry.create_component_instance(
            meta.component_id,
            params,
            random_state=42,
        )
        assert instance is not None
        if meta.supports_random_state:
            assert applied["random_state"] == 42


@pytest.mark.unit
def test_registry_rejects_unknown_voting_stacking_and_custom_components() -> None:
    registry = get_default_registry()
    for forbidden in (
        "clf_voting",
        "clf_stacking",
        "custom_python_transformer",
        "xgboost_external",
    ):
        assert registry.has(forbidden) is False
        with pytest.raises(PipelineError) as exc:
            registry.get(forbidden)
        assert exc.value.error_info.code == PipelineErrorCode.UNKNOWN_COMPONENT.value
