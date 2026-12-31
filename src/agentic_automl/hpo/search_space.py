"""M2.1 — Registry-driven search-space derivation and deterministic trial validation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from agentic_automl.contracts import ErrorCategory
from agentic_automl.data import DatasetProfile, TaskUnderstandingAssessment
from agentic_automl.hpo.schemas import (
    CandidateSearchSpace,
    HPOError,
    HPOErrorCode,
    SearchDimensionSpec,
    make_hpo_error,
)
from agentic_automl.pipelines import (
    ComponentRegistry,
    ParameterSearchSpace,
    ParameterSpec,
    PipelineSpecification,
    SearchSpaceKind,
    get_default_registry,
    validate_pipeline_specification,
)


def canonical_params_hash(params: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 digest for suggested parameter configurations."""
    encoded = json.dumps(
        dict(params), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class SearchSpaceManager:
    """Derives bounded Optuna search spaces strictly from P1 component registry metadata."""

    def __init__(self, registry: ComponentRegistry | None = None) -> None:
        self._registry = registry if registry is not None else get_default_registry()

    def _validate_override(
        self,
        pspec: ParameterSpec,
        override: ParameterSearchSpace,
    ) -> ParameterSearchSpace:
        base = pspec.search_space
        assert base is not None
        if override.kind == SearchSpaceKind.CATEGORICAL:
            if not set(override.choices).issubset(set(pspec.choices)):
                raise HPOError(
                    make_hpo_error(
                        HPOErrorCode.INVALID_SEARCH_SPACE,
                        f"Override choices for '{pspec.name}' exceed P1 allowed choices",
                        category=ErrorCategory.VALIDATION,
                        details={"parameter": pspec.name},
                    )
                )
            return override

        if pspec.min_value is not None and float(override.low or 0) < float(pspec.min_value):
            raise HPOError(
                make_hpo_error(
                    HPOErrorCode.INVALID_SEARCH_SPACE,
                    f"Override low for '{pspec.name}' is below P1 min_value",
                    category=ErrorCategory.VALIDATION,
                    details={"parameter": pspec.name},
                )
            )
        if pspec.max_value is not None and float(override.high or 0) > float(pspec.max_value):
            raise HPOError(
                make_hpo_error(
                    HPOErrorCode.INVALID_SEARCH_SPACE,
                    f"Override high for '{pspec.name}' exceeds P1 max_value",
                    category=ErrorCategory.VALIDATION,
                    details={"parameter": pspec.name},
                )
            )
        return override

    def derive_search_space(
        self,
        spec: PipelineSpecification,
        *,
        dataset_profile: DatasetProfile | None = None,
        overrides: Mapping[str, ParameterSearchSpace] | None = None,
    ) -> CandidateSearchSpace:
        """Derive validated CandidateSearchSpace from P1 registry tunable parameters."""
        if not self._registry.has(spec.estimator.component_id):
            raise HPOError(
                make_hpo_error(
                    HPOErrorCode.INVALID_SEARCH_SPACE,
                    f"Unknown estimator '{spec.estimator.component_id}' in P1 registry",
                    category=ErrorCategory.VALIDATION,
                )
            )

        overrides_map = dict(overrides or {})
        dimensions: list[SearchDimensionSpec] = []
        known_override_keys: set[str] = set()

        est_id = spec.estimator.component_id
        for pspec in self._registry.get_tunable_parameters(est_id):
            opt_name = f"estimator.{pspec.name}"
            known_override_keys.update({opt_name, pspec.name})
            chosen_space = pspec.search_space
            assert chosen_space is not None
            if opt_name in overrides_map:
                chosen_space = self._validate_override(pspec, overrides_map[opt_name])
            elif pspec.name in overrides_map:
                chosen_space = self._validate_override(pspec, overrides_map[pspec.name])
            dimensions.append(
                SearchDimensionSpec(
                    optuna_name=opt_name,
                    target_role="estimator",
                    component_id=est_id,
                    param_name=pspec.name,
                    space=chosen_space,
                )
            )

        fs_id: str | None = None
        if spec.preprocessing.feature_selection is not None:
            fs_id = spec.preprocessing.feature_selection.component_id
            if not self._registry.has(fs_id):
                raise HPOError(
                    make_hpo_error(
                        HPOErrorCode.INVALID_SEARCH_SPACE,
                        f"Unknown feature selector '{fs_id}' in P1 registry",
                        category=ErrorCategory.VALIDATION,
                    )
                )
            n_features = (
                len(spec.columns.numerical_columns) + len(spec.columns.categorical_columns)
            )
            if dataset_profile is not None:
                n_features = max(n_features, len(dataset_profile.columns) - 1)
            for pspec in self._registry.get_tunable_parameters(fs_id):
                opt_name = f"feature_selection.{pspec.name}"
                known_override_keys.update({opt_name, pspec.name})
                chosen_space = pspec.search_space
                assert chosen_space is not None
                if opt_name in overrides_map:
                    chosen_space = self._validate_override(pspec, overrides_map[opt_name])
                if fs_id == "selector_select_k_best" and pspec.name == "k":
                    max_k = max(1, n_features)
                    if max_k <= int(chosen_space.low or 2):
                        continue
                    chosen_space = ParameterSearchSpace(
                        kind=SearchSpaceKind.INT_UNIFORM,
                        low=int(chosen_space.low or 2),
                        high=min(int(chosen_space.high or 50), max_k),
                        step=1,
                    )
                dimensions.append(
                    SearchDimensionSpec(
                        optuna_name=opt_name,
                        target_role="feature_selection",
                        component_id=fs_id,
                        param_name=pspec.name,
                        space=chosen_space,
                    )
                )

        unknown_overrides = set(overrides_map.keys()) - known_override_keys
        if unknown_overrides:
            raise HPOError(
                make_hpo_error(
                    HPOErrorCode.INVALID_SEARCH_SPACE,
                    f"Search-space overrides reference {len(unknown_overrides)} non-tunable or "
                    "unknown parameter(s)",
                    category=ErrorCategory.VALIDATION,
                )
            )

        return CandidateSearchSpace(
            base_candidate_id=spec.candidate_id,
            estimator_id=est_id,
            feature_selector_id=fs_id,
            registry_version=self._registry.registry_version,
            dimensions=tuple(dimensions),
        )

    def apply_trial_params(
        self,
        base_spec: PipelineSpecification,
        suggested_params: Mapping[str, Any],
        *,
        trial_candidate_id: str,
    ) -> PipelineSpecification:
        """Apply trial parameters onto a fresh immutable PipelineSpecification."""
        est_params = dict(base_spec.estimator.params)
        fs_spec = base_spec.preprocessing.feature_selection
        fs_params = dict(fs_spec.params) if fs_spec is not None else {}

        for key, val in suggested_params.items():
            if key.startswith("estimator."):
                est_params[key.split(".", 1)[1]] = val
            elif key.startswith("feature_selection."):
                fs_params[key.split(".", 1)[1]] = val
            else:
                est_params[key] = val

        new_fs = (
            fs_spec.model_copy(update={"params": fs_params})
            if fs_spec is not None
            else None
        )
        new_prep = base_spec.preprocessing.model_copy(update={"feature_selection": new_fs})
        new_est = base_spec.estimator.model_copy(update={"params": est_params})
        return base_spec.model_copy(
            update={
                "candidate_id": trial_candidate_id,
                "preprocessing": new_prep,
                "estimator": new_est,
            }
        )

    def validate_trial_spec(
        self,
        trial_spec: PipelineSpecification,
        *,
        dataset_profile: DatasetProfile,
        task_assessment: TaskUnderstandingAssessment,
    ) -> tuple[bool, tuple[str, ...]]:
        """Validate trial specification against P1 + conditional compatibility rules before M1."""
        p1_res = validate_pipeline_specification(
            trial_spec,
            dataset_profile=dataset_profile,
            task_assessment=task_assessment,
            registry=self._registry,
        )
        reasons = [err.message for err in p1_res.errors]

        # Conditional hyperparameter compatibility checks.
        est_id = trial_spec.estimator.component_id
        est_params = trial_spec.estimator.params
        if est_id == "clf_logistic_regression":
            l1_ratio = float(est_params.get("l1_ratio", 0.0) or 0.0)
            solver = str(est_params.get("solver", "lbfgs"))
            if 0.0 < l1_ratio < 1.0 and solver != "saga":
                reasons.append(
                    "clf_logistic_regression with 0 < l1_ratio < 1 requires solver='saga'"
                )
            elif l1_ratio == 1.0 and solver not in {"saga", "liblinear"}:
                reasons.append(
                    "clf_logistic_regression with l1_ratio=1.0 requires solver='saga' "
                    "or 'liblinear'"
                )

        return len(reasons) == 0, tuple(reasons)
