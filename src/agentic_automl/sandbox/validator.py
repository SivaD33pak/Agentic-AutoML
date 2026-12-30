"""P4.1 — Independent final-artifact validator for assembled P3 pipelines."""

from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from agentic_automl.data import DatasetProfile, TaskUnderstandingAssessment
from agentic_automl.pipelines import (
    AssembledPipelineArtifact,
    AssemblyStatus,
    ComponentRegistry,
    get_default_registry,
    validate_pipeline_specification,
)
from agentic_automl.sandbox.schemas import ArtifactCheckResult, ArtifactValidationReport

_DISALLOWED_META_CLASS_NAMES = frozenset(
    {
        "VotingClassifier",
        "VotingRegressor",
        "StackingClassifier",
        "StackingRegressor",
        "FunctionTransformer",
    }
)


def _iter_pipeline_objects(obj: Any) -> list[Any]:
    """Flatten nested Pipeline and ColumnTransformer components for inspection."""
    items: list[Any] = [obj]
    if isinstance(obj, Pipeline):
        for _, step_obj in obj.steps:
            if step_obj not in ("passthrough", "drop", None):
                items.extend(_iter_pipeline_objects(step_obj))
    elif isinstance(obj, ColumnTransformer):
        for _, trans_obj, _ in obj.transformers:
            if trans_obj not in ("passthrough", "drop", None):
                items.extend(_iter_pipeline_objects(trans_obj))
        for _, trans_obj, _ in getattr(obj, "transformers_", ()):
            if trans_obj not in ("passthrough", "drop", None):
                items.extend(_iter_pipeline_objects(trans_obj))
    return items


def is_sklearn_object_fitted(obj: Any) -> bool:
    """Return True if a Pipeline, ColumnTransformer, or estimator exhibits fitted state."""
    if obj in ("passthrough", "drop", None):
        return False
    for component in _iter_pipeline_objects(obj):
        if type(component).__name__ in _DISALLOWED_META_CLASS_NAMES:
            return True
        try:
            check_is_fitted(component)
            return True
        except NotFittedError:
            pass
        except Exception:
            pass
        for attr in getattr(component, "__dict__", {}):
            if attr.endswith("_") and not attr.startswith("__"):
                return True
    return False


def _expected_component_class_matches(
    instance: Any,
    component_id: str,
    registry: ComponentRegistry,
) -> bool:
    expected_cls = registry.get_component_class(component_id)
    return type(instance) is expected_cls


def _verify_params_match(
    instance: Any,
    *,
    component_id: str,
    spec_params: dict[str, Any],
    random_state: int | None,
    registry: ComponentRegistry,
) -> list[str]:
    expected = registry.resolve_effective_params(
        component_id,
        spec_params,
        random_state=random_state,
    )
    actual = instance.get_params(deep=False)
    mismatches: list[str] = []
    for key, exp_val in expected.items():
        if key not in actual:
            mismatches.append(f"{component_id}: missing param '{key}' on constructed object")
            continue
        act_val = actual[key]
        if component_id == "selector_select_k_best" and key == "score_func":
            act_name = getattr(act_val, "__name__", None)
            if act_name != exp_val:
                mismatches.append(
                    f"{component_id}.score_func mismatch (expected={exp_val}, got={act_name})"
                )
        elif act_val != exp_val:
            mismatches.append(
                f"{component_id}.{key} mismatch (expected={exp_val!r}, got={act_val!r})"
            )
    return mismatches


def validate_pipeline_artifact(
    artifact: Any,
    *,
    dataset_profile: DatasetProfile,
    task_assessment: TaskUnderstandingAssessment,
    registry: ComponentRegistry | None = None,
) -> ArtifactValidationReport:
    """Independently validate a complete P3 assembled pipeline before sandbox execution."""
    reg = registry if registry is not None else get_default_registry()
    checks: list[ArtifactCheckResult] = []
    failures: list[str] = []
    warnings: list[str] = []

    def _add_check(name: str, passed: bool, message: str) -> None:
        checks.append(
            ArtifactCheckResult(
                check_name=name,
                passed=passed,
                severity="info" if passed else "error",
                message=message,
            )
        )
        if not passed:
            failures.append(message)

    # 1. Structured artifact boundary: reject arbitrary strings/code/bytes/dicts/callables.
    if not isinstance(artifact, AssembledPipelineArtifact):
        _add_check(
            "structured_input_boundary",
            False,
            f"Unsupported execution input type '{type(artifact).__name__}'; "
            "only structured P1-P3 AssembledPipelineArtifact is accepted",
        )
        return ArtifactValidationReport(
            valid=False,
            checks=tuple(checks),
            failure_reasons=tuple(failures),
        )
    _add_check("structured_input_boundary", True, "Input is a structured P3 artifact")

    if artifact.result.status != AssemblyStatus.SUCCEEDED or artifact.pipeline is None:
        _add_check(
            "assembly_status",
            False,
            "P3 assembly result is not SUCCEEDED or pipeline object is missing",
        )
        return ArtifactValidationReport(
            valid=False,
            checks=tuple(checks),
            failure_reasons=tuple(failures),
        )
    _add_check("assembly_status", True, "P3 assembly succeeded")

    # 2. Independent P1 specification & D2/D3 compatibility verification.
    spec = artifact.spec
    spec_val = validate_pipeline_specification(
        spec,
        dataset_profile=dataset_profile,
        task_assessment=task_assessment,
        registry=reg,
    )
    if not spec_val.valid:
        for err in spec_val.errors:
            failures.append(err.message)
        checks.append(
            ArtifactCheckResult(
                check_name="p1_spec_validation",
                passed=False,
                severity="error",
                message=f"Specification failed P1 validation ({len(spec_val.errors)} errors)",
            )
        )
    else:
        _add_check("p1_spec_validation", True, "Specification passed independent P1 validation")

    # 3. Provenance & version/hash consistency.
    res = artifact.result
    hash_ok = (
        res.spec_version == spec.spec_version
        and res.registry_version == reg.registry_version
        and res.candidate_id == spec.candidate_id
        and res.dataset_reference.dataset_id == spec.dataset_reference.dataset_id
        and res.dataset_reference.dataset_version == spec.dataset_reference.dataset_version
        and res.dataset_reference.fingerprint_sha256
        == spec.dataset_reference.fingerprint_sha256
        and res.estimator_id == spec.estimator.component_id
        and artifact.preprocessing_result.spec_config_hash == spec.config_hash()
        and res.full_config_hash is not None
    )
    _add_check(
        "provenance_consistency",
        hash_ok,
        (
            "P1/P2/P3 versions, dataset reference, and config hashes match"
            if hash_ok
            else "Provenance/version/hash mismatch detected across P1/P2/P3 metadata"
        ),
    )

    # 4. Pipeline structural inspection & allowlisted class verification.
    pipe = artifact.pipeline
    if not isinstance(pipe, Pipeline) or len(pipe.steps) != 2:
        _add_check(
            "pipeline_structure",
            False,
            "Assembled pipeline must be a 2-stage sklearn Pipeline",
        )
        return ArtifactValidationReport(
            valid=False,
            checks=tuple(checks),
            failure_reasons=tuple(failures),
            full_config_hash=res.full_config_hash,
            registry_version=res.registry_version,
            schema_version=res.spec_version,
        )

    step_names = [name for name, _ in pipe.steps]
    if step_names != ["preprocessor", "estimator"]:
        _add_check(
            "pipeline_structure",
            False,
            f"Pipeline stage names must be ['preprocessor', 'estimator'], got {step_names}",
        )
    else:
        _add_check("pipeline_structure", True, "2-stage ['preprocessor', 'estimator'] verified")

    # Reject prohibited Voting/Stacking/FunctionTransformer anywhere in the object tree.
    disallowed_found = [
        type(obj).__name__
        for obj in _iter_pipeline_objects(pipe)
        if type(obj).__name__ in _DISALLOWED_META_CLASS_NAMES
    ]
    _add_check(
        "disallowed_components_absent",
        len(disallowed_found) == 0,
        (
            "No disallowed meta-estimators or custom transformers present"
            if not disallowed_found
            else f"Disallowed component class detected: {disallowed_found}"
        ),
    )

    prep_stage = pipe.named_steps["preprocessor"]
    est_stage = pipe.named_steps["estimator"]

    # 5. Preprocessing stage & branch class/parameter verification.
    if not spec.preprocessing.enabled:
        _add_check(
            "preprocessing_stage",
            prep_stage == "passthrough",
            (
                "Disabled preprocessing uses explicit 'passthrough'"
                if prep_stage == "passthrough"
                else "Disabled preprocessing must use 'passthrough' stage"
            ),
        )
    else:
        prep_ok = True
        prep_reasons: list[str] = []
        ct_obj: Any = prep_stage
        if spec.preprocessing.feature_selection is not None:
            if not isinstance(prep_stage, Pipeline) or [n for n, _ in prep_stage.steps] != [
                "column_transformer",
                "feature_selection",
            ]:
                prep_ok = False
                prep_reasons.append(
                    "Preprocessing with feature selection must be "
                    "Pipeline(['column_transformer', 'feature_selection'])"
                )
            else:
                ct_obj = prep_stage.named_steps["column_transformer"]
                fs_obj = prep_stage.named_steps["feature_selection"]
                fs_spec = spec.preprocessing.feature_selection
                if not _expected_component_class_matches(fs_obj, fs_spec.component_id, reg):
                    prep_ok = False
                    prep_reasons.append(
                        f"Feature selector class mismatch for '{fs_spec.component_id}'"
                    )
                else:
                    prep_reasons.extend(
                        _verify_params_match(
                            fs_obj,
                            component_id=fs_spec.component_id,
                            spec_params=fs_spec.params,
                            random_state=spec.random_state,
                            registry=reg,
                        )
                    )
                    if prep_reasons:
                        prep_ok = False

        if not isinstance(ct_obj, ColumnTransformer):
            prep_ok = False
            prep_reasons.append("Preprocessor stage must contain a ColumnTransformer")
        else:
            branch_map = {name: (trans, cols) for name, trans, cols in ct_obj.transformers}
            for branch_name, expected_cols, branch_steps in (
                ("numerical", spec.columns.numerical_columns, spec.preprocessing.numerical_steps),
                (
                    "categorical",
                    spec.columns.categorical_columns,
                    spec.preprocessing.categorical_steps,
                ),
            ):
                if not expected_cols:
                    continue
                if branch_name not in branch_map:
                    prep_ok = False
                    prep_reasons.append(f"Missing '{branch_name}' ColumnTransformer branch")
                    continue
                branch_obj, actual_cols = branch_map[branch_name]
                if tuple(actual_cols) != expected_cols:
                    prep_ok = False
                    prep_reasons.append(f"Column order/set mismatch in '{branch_name}' branch")
                if not branch_steps:
                    if branch_obj != "passthrough":
                        prep_ok = False
                        prep_reasons.append(
                            f"Empty '{branch_name}' steps must map to 'passthrough'"
                        )
                else:
                    if not isinstance(branch_obj, Pipeline) or len(branch_obj.steps) != len(
                        branch_steps
                    ):
                        prep_ok = False
                        prep_reasons.append(
                            f"Step count mismatch in '{branch_name}' preprocessing branch"
                        )
                    else:
                        for (_, step_inst), step_spec in zip(
                            branch_obj.steps, branch_steps, strict=True
                        ):
                            if not _expected_component_class_matches(
                                step_inst, step_spec.component_id, reg
                            ):
                                prep_ok = False
                                prep_reasons.append(
                                    f"Component class mismatch for '{step_spec.component_id}'"
                                )
                            else:
                                mismatches = _verify_params_match(
                                    step_inst,
                                    component_id=step_spec.component_id,
                                    spec_params=step_spec.params,
                                    random_state=spec.random_state,
                                    registry=reg,
                                )
                                if mismatches:
                                    prep_ok = False
                                    prep_reasons.extend(mismatches)

        _add_check(
            "preprocessing_stage",
            prep_ok,
            (
                "Preprocessing branches and parameters match P1 specification"
                if prep_ok
                else "; ".join(prep_reasons)
            ),
        )

    # 6. Estimator class & parameter verification.
    if reg.has(spec.estimator.component_id):
        est_cls_ok = _expected_component_class_matches(
            est_stage, spec.estimator.component_id, reg
        )
        if not est_cls_ok:
            _add_check(
                "estimator_stage",
                False,
                f"Estimator object '{type(est_stage).__name__}' does not match "
                f"registered '{spec.estimator.component_id}'",
            )
        else:
            est_mismatches = _verify_params_match(
                est_stage,
                component_id=spec.estimator.component_id,
                spec_params=spec.estimator.params,
                random_state=spec.random_state,
                registry=reg,
            )
            _add_check(
                "estimator_stage",
                len(est_mismatches) == 0,
                (
                    "Estimator class and validated parameters match P1 specification"
                    if not est_mismatches
                    else "; ".join(est_mismatches)
                ),
            )

    # 7. Unfitted-state invariant check across complete pipeline tree.
    fitted = is_sklearn_object_fitted(pipe)
    _add_check(
        "unfitted_state",
        not fitted,
        (
            "Pipeline and all nested transformers/estimator are strictly unfitted"
            if not fitted
            else "Pre-fitted pipeline state detected and rejected before training"
        ),
    )

    return ArtifactValidationReport(
        valid=len(failures) == 0,
        checks=tuple(checks),
        failure_reasons=tuple(failures),
        warnings=tuple(warnings),
        full_config_hash=res.full_config_hash,
        registry_version=res.registry_version,
        schema_version=res.spec_version,
    )
