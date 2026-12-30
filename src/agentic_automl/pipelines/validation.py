"""P1.3 — Deterministic pipeline specification and compatibility validator."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from agentic_automl.contracts import ErrorCategory, ErrorInfo
from agentic_automl.data import (
    AccuracyLabel,
    DatasetProfile,
    LogicalColumnType,
    PlanningReadiness,
    ProfilingStatus,
    TaskType,
    TaskUnderstandingAssessment,
)
from agentic_automl.pipelines.errors import PipelineErrorCode, make_pipeline_error
from agentic_automl.pipelines.registry import (
    ComponentMetadata,
    ComponentRegistry,
    ParameterSpec,
    get_default_registry,
)
from agentic_automl.pipelines.schemas import (
    REGISTRY_VERSION,
    SUPPORTED_PIPELINE_SCHEMA_VERSIONS,
    ComponentRole,
    ParameterValueType,
    PipelineProvenanceSnapshot,
    PipelineSpecification,
    PipelineTaskType,
    SpecValidationResult,
    ValidationFinding,
    ValidationSeverity,
)

_NUMERICAL_COMPATIBLE_TYPES = frozenset(
    {LogicalColumnType.INTEGER, LogicalColumnType.FLOAT, LogicalColumnType.BOOLEAN}
)
_CATEGORICAL_COMPATIBLE_TYPES = frozenset(
    {
        LogicalColumnType.CATEGORICAL,
        LogicalColumnType.BOOLEAN,
        LogicalColumnType.TEXT_LIKE,
        LogicalColumnType.DATE_LIKE,
    }
)
_TASK_MAPPING = {
    TaskType.BINARY_CLASSIFICATION: PipelineTaskType.BINARY_CLASSIFICATION,
    TaskType.MULTICLASS_CLASSIFICATION: PipelineTaskType.MULTICLASS_CLASSIFICATION,
    TaskType.REGRESSION: PipelineTaskType.REGRESSION,
}
_CLASSIFICATION_SCORE_FUNCS = frozenset({"f_classif", "mutual_info_classif"})
_REGRESSION_SCORE_FUNCS = frozenset({"f_regression", "mutual_info_regression"})


def _record_failure(
    findings: list[ValidationFinding],
    errors: list[ErrorInfo],
    *,
    code: PipelineErrorCode,
    field_path: str,
    message: str,
    component_id: str | None = None,
    category: ErrorCategory = ErrorCategory.VALIDATION,
    details: Mapping[str, Any] | None = None,
) -> None:
    findings.append(
        ValidationFinding(
            code=code.value,
            severity=ValidationSeverity.ERROR,
            field_path=field_path,
            component_id=component_id,
            message=message,
        )
    )
    errors.append(
        make_pipeline_error(
            code,
            message,
            category=category,
            producer="P1",
            details=details,
        )
    )


def _validate_parameter_value(
    pspec: ParameterSpec,
    value: Any,
) -> str | None:
    """Validate one parameter value strictly (no silent coercion; bool != int)."""
    if value is None:
        if pspec.nullable:
            return None
        return f"Parameter '{pspec.name}' cannot be null"

    if pspec.value_type == ParameterValueType.BOOL:
        if not isinstance(value, bool):
            return f"Parameter '{pspec.name}' must be a boolean"
        return None

    if pspec.value_type == ParameterValueType.INT:
        if isinstance(value, bool) or not isinstance(value, int):
            return f"Parameter '{pspec.name}' must be an integer"
        if pspec.min_value is not None and value < pspec.min_value:
            return f"Parameter '{pspec.name}' must be >= {pspec.min_value}"
        if pspec.max_value is not None and value > pspec.max_value:
            return f"Parameter '{pspec.name}' must be <= {pspec.max_value}"
        return None

    if pspec.value_type == ParameterValueType.FLOAT:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"Parameter '{pspec.name}' must be a finite number"
        fval = float(value)
        if not math.isfinite(fval):
            return f"Parameter '{pspec.name}' must be finite"
        if pspec.min_value is not None and fval < float(pspec.min_value):
            return f"Parameter '{pspec.name}' must be >= {pspec.min_value}"
        if pspec.max_value is not None and fval > float(pspec.max_value):
            return f"Parameter '{pspec.name}' must be <= {pspec.max_value}"
        return None

    if pspec.value_type == ParameterValueType.STRING:
        if not isinstance(value, str) or not value:
            return f"Parameter '{pspec.name}' must be a non-empty string"
        return None

    if pspec.value_type == ParameterValueType.ENUM:
        if value not in pspec.choices:
            return f"Parameter '{pspec.name}' must be one of {list(pspec.choices)}"
        return None

    if pspec.value_type == ParameterValueType.STRING_LIST_LIST:
        if not isinstance(value, list) or not value:
            return f"Parameter '{pspec.name}' must be a non-empty list of category lists"
        for sub in value:
            if not isinstance(sub, list) or not sub or not all(isinstance(x, str) for x in sub):
                return f"Parameter '{pspec.name}' entries must be non-empty string lists"
        return None

    return f"Unsupported parameter type '{pspec.value_type.value}'"


def _validate_component_params(
    meta: ComponentMetadata,
    params: Mapping[str, Any],
    *,
    field_path: str,
    findings: list[ValidationFinding],
    errors: list[ErrorInfo],
) -> None:
    pmap = meta.parameter_map()
    for p_name in params:
        if p_name not in pmap:
            _record_failure(
                findings,
                errors,
                code=PipelineErrorCode.INVALID_PARAMETER,
                field_path=f"{field_path}.params.{p_name}",
                component_id=meta.component_id,
                message=(
                    f"Unknown parameter '{p_name}' for component '{meta.component_id}'"
                ),
                details={"component_id": meta.component_id, "parameter": p_name},
            )
    for pspec in meta.parameters:
        if pspec.required and pspec.name not in params:
            _record_failure(
                findings,
                errors,
                code=PipelineErrorCode.INVALID_PARAMETER,
                field_path=f"{field_path}.params.{pspec.name}",
                component_id=meta.component_id,
                message=(
                    f"Required parameter '{pspec.name}' is missing for '{meta.component_id}'"
                ),
                details={"component_id": meta.component_id, "parameter": pspec.name},
            )
            continue
        if pspec.name in params:
            err_msg = _validate_parameter_value(pspec, params[pspec.name])
            if err_msg is not None:
                _record_failure(
                    findings,
                    errors,
                    code=PipelineErrorCode.INVALID_PARAMETER,
                    field_path=f"{field_path}.params.{pspec.name}",
                    component_id=meta.component_id,
                    message=err_msg,
                    details={"component_id": meta.component_id, "parameter": pspec.name},
                )


def _check_dependency(
    registry: ComponentRegistry,
    meta: ComponentMetadata,
    *,
    field_path: str,
    findings: list[ValidationFinding],
    errors: list[ErrorInfo],
) -> None:
    ok, installed = registry.check_dependency_available(meta.component_id)
    if not ok:
        _record_failure(
            findings,
            errors,
            code=PipelineErrorCode.DEPENDENCY_UNAVAILABLE,
            field_path=field_path,
            component_id=meta.component_id,
            category=ErrorCategory.CONFIGURATION,
            message=(
                f"Required dependency '{meta.required_dependency}>={meta.min_dependency_version}' "
                f"for '{meta.component_id}' is unavailable (found={installed})"
            ),
            details={"component_id": meta.component_id, "dependency": meta.required_dependency},
        )


def validate_pipeline_specification(
    spec: PipelineSpecification,
    *,
    dataset_profile: DatasetProfile,
    task_assessment: TaskUnderstandingAssessment,
    registry: ComponentRegistry | None = None,
) -> SpecValidationResult:
    """Deterministically validate a PipelineSpecification against D2, D3, and P1."""
    reg = registry if registry is not None else get_default_registry()
    findings: list[ValidationFinding] = []
    errors: list[ErrorInfo] = []

    # 1. Schema & registry versions.
    if spec.spec_version not in SUPPORTED_PIPELINE_SCHEMA_VERSIONS:
        _record_failure(
            findings,
            errors,
            code=PipelineErrorCode.UNSUPPORTED_SCHEMA_VERSION,
            field_path="spec_version",
            message=f"Unsupported pipeline specification version '{spec.spec_version}'",
            details={"spec_version": spec.spec_version},
        )
    if spec.registry_version != reg.registry_version or spec.registry_version != REGISTRY_VERSION:
        _record_failure(
            findings,
            errors,
            code=PipelineErrorCode.UNSUPPORTED_REGISTRY_VERSION,
            field_path="registry_version",
            message=(
                f"Specification registry_version '{spec.registry_version}' does not match "
                f"active registry '{reg.registry_version}'"
            ),
            details={
                "spec_registry_version": spec.registry_version,
                "active_registry_version": reg.registry_version,
            },
        )

    # 2. Authoritative D3 readiness & D2 profile evidence checks.
    if (
        not task_assessment.is_planning_ready
        or task_assessment.planning_readiness == PlanningReadiness.BLOCKED
    ):
        _record_failure(
            findings,
            errors,
            code=PipelineErrorCode.TASK_NOT_READY,
            field_path="task_assessment",
            message="D3 planning readiness is blocked; pipeline specification cannot be accepted",
            details={"planning_readiness": task_assessment.planning_readiness.value},
        )

    if (
        dataset_profile.status == ProfilingStatus.FAILED
        or dataset_profile.schema_accuracy.label
        in {
            AccuracyLabel.UNAVAILABLE,
            AccuracyLabel.INCOMPLETE,
        }
    ):
        _record_failure(
            findings,
            errors,
            code=PipelineErrorCode.COMPATIBILITY_FAILED,
            field_path="dataset_profile",
            message="D2 dataset schema evidence is incomplete or unavailable",
            details={"profiling_status": dataset_profile.status.value},
        )

    # 3. Exact dataset version & target alignment across spec, D2, and D3.
    for owner_name, ref in (
        ("dataset_profile", dataset_profile.dataset_reference),
        ("task_assessment", task_assessment.dataset_reference),
    ):
        if (
            spec.dataset_reference.dataset_id != ref.dataset_id
            or spec.dataset_reference.dataset_version != ref.dataset_version
            or spec.dataset_reference.fingerprint_sha256 != ref.fingerprint_sha256
        ):
            _record_failure(
                findings,
                errors,
                code=PipelineErrorCode.COMPATIBILITY_FAILED,
                field_path="dataset_reference",
                message=f"Specification dataset reference does not match {owner_name}",
                details={"mismatch_owner": owner_name},
            )

    if spec.target_column != dataset_profile.confirmed_target_column:
        _record_failure(
            findings,
            errors,
            code=PipelineErrorCode.COMPATIBILITY_FAILED,
            field_path="target_column",
            message="Specification target_column does not match D2 confirmed_target_column",
        )
    if spec.target_column != task_assessment.target_suitability.target_column:
        _record_failure(
            findings,
            errors,
            code=PipelineErrorCode.COMPATIBILITY_FAILED,
            field_path="target_column",
            message="Specification target_column does not match D3 target_suitability",
        )

    assessed_task = _TASK_MAPPING.get(task_assessment.task_interpretation.task_type)
    if assessed_task is None:
        _record_failure(
            findings,
            errors,
            code=PipelineErrorCode.TASK_INCOMPATIBLE,
            field_path="task_type",
            message=(
                f"D3 task '{task_assessment.task_interpretation.task_type.value}' "
                "is not a supported supervised pipeline task"
            ),
        )
    elif assessed_task != spec.task_type:
        _record_failure(
            findings,
            errors,
            code=PipelineErrorCode.TASK_INCOMPATIBLE,
            field_path="task_type",
            message=(
                f"Specification task_type '{spec.task_type.value}' mismatches "
                f"D3 assessed task '{assessed_task.value}'"
            ),
        )

    # 4. Dataset schema & feature-group compatibility checks.
    profile_cols = {c.column_name: c for c in dataset_profile.columns}
    missing_info_map = {m.column_name: m for m in dataset_profile.missingness.columns}
    expected_features = {
        c.column_name for c in dataset_profile.columns if c.column_name != spec.target_column
    }
    declared_num = list(spec.columns.numerical_columns)
    declared_cat = list(spec.columns.categorical_columns)
    declared_all = set(declared_num) | set(declared_cat)

    unmapped = expected_features - declared_all
    unknown_cols = declared_all - expected_features
    if unknown_cols:
        _record_failure(
            findings,
            errors,
            code=PipelineErrorCode.COLUMN_MAPPING_INVALID,
            field_path="columns",
            message=(
                f"Specification references {len(unknown_cols)} unknown or target feature column(s)"
            ),
            details={"unknown_column_count": len(unknown_cols)},
        )
    if unmapped:
        _record_failure(
            findings,
            errors,
            code=PipelineErrorCode.COLUMN_MAPPING_INVALID,
            field_path="columns",
            message=f"Specification leaves {len(unmapped)} dataset feature column(s) unmapped",
            details={"unmapped_column_count": len(unmapped)},
        )

    for col in declared_num:
        cinfo = profile_cols.get(col)
        if cinfo is not None and cinfo.logical_type not in _NUMERICAL_COMPATIBLE_TYPES:
            _record_failure(
                findings,
                errors,
                code=PipelineErrorCode.COLUMN_MAPPING_INVALID,
                field_path="columns.numerical_columns",
                message=(
                    f"Column assigned to numerical branch has incompatible D2 type "
                    f"'{cinfo.logical_type.value}'"
                ),
                details={"logical_type": cinfo.logical_type.value},
            )

    for col in declared_cat:
        cinfo = profile_cols.get(col)
        if cinfo is not None and cinfo.logical_type not in _CATEGORICAL_COMPATIBLE_TYPES:
            _record_failure(
                findings,
                errors,
                code=PipelineErrorCode.COLUMN_MAPPING_INVALID,
                field_path="columns.categorical_columns",
                message=(
                    f"Column assigned to categorical branch has incompatible D2 type "
                    f"'{cinfo.logical_type.value}'"
                ),
                details={"logical_type": cinfo.logical_type.value},
            )

    # 5. Preprocessing steps, roles, ordering & estimator resolution.
    num_metas: list[ComponentMetadata] = []
    for idx, step in enumerate(spec.preprocessing.numerical_steps):
        fpath = f"preprocessing.numerical_steps[{idx}]"
        if not reg.has(step.component_id):
            _record_failure(
                findings,
                errors,
                code=PipelineErrorCode.UNKNOWN_COMPONENT,
                field_path=fpath,
                component_id=step.component_id,
                message=f"Unknown numerical preprocessing component '{step.component_id}'",
            )
            continue
        meta = reg.get(step.component_id)
        if meta.role not in {ComponentRole.NUMERICAL_IMPUTER, ComponentRole.SCALER}:
            _record_failure(
                findings,
                errors,
                code=PipelineErrorCode.INVALID_ROLE,
                field_path=fpath,
                component_id=step.component_id,
                message=(
                    f"Component '{step.component_id}' has role '{meta.role.value}', "
                    "not permitted in numerical_steps"
                ),
            )
            continue
        num_metas.append(meta)
        _validate_component_params(
            meta, step.params, field_path=fpath, findings=findings, errors=errors
        )
        _check_dependency(reg, meta, field_path=fpath, findings=findings, errors=errors)

    # Check numerical ordering (imputer before scaler, no duplicate role).
    seen_num_roles: list[ComponentRole] = [m.role for m in num_metas]
    if len(set(seen_num_roles)) != len(seen_num_roles):
        _record_failure(
            findings,
            errors,
            code=PipelineErrorCode.COMPATIBILITY_FAILED,
            field_path="preprocessing.numerical_steps",
            message="Duplicate component roles in numerical_steps are not supported",
        )
    if (
        ComponentRole.SCALER in seen_num_roles
        and ComponentRole.NUMERICAL_IMPUTER in seen_num_roles
        and seen_num_roles.index(ComponentRole.SCALER)
        < seen_num_roles.index(ComponentRole.NUMERICAL_IMPUTER)
    ):
        _record_failure(
            findings,
            errors,
            code=PipelineErrorCode.COMPATIBILITY_FAILED,
            field_path="preprocessing.numerical_steps",
            message="Numerical imputation must precede scaling",
        )

    cat_metas: list[ComponentMetadata] = []
    for idx, step in enumerate(spec.preprocessing.categorical_steps):
        fpath = f"preprocessing.categorical_steps[{idx}]"
        if not reg.has(step.component_id):
            _record_failure(
                findings,
                errors,
                code=PipelineErrorCode.UNKNOWN_COMPONENT,
                field_path=fpath,
                component_id=step.component_id,
                message=f"Unknown categorical preprocessing component '{step.component_id}'",
            )
            continue
        meta = reg.get(step.component_id)
        if meta.role not in {ComponentRole.CATEGORICAL_IMPUTER, ComponentRole.ENCODER}:
            _record_failure(
                findings,
                errors,
                code=PipelineErrorCode.INVALID_ROLE,
                field_path=fpath,
                component_id=step.component_id,
                message=(
                    f"Component '{step.component_id}' has role '{meta.role.value}', "
                    "not permitted in categorical_steps"
                ),
            )
            continue
        cat_metas.append(meta)
        _validate_component_params(
            meta, step.params, field_path=fpath, findings=findings, errors=errors
        )
        _check_dependency(reg, meta, field_path=fpath, findings=findings, errors=errors)

        if step.component_id == "encoder_ordinal" and "categories" in step.params:
            cats = step.params["categories"]
            if isinstance(cats, list) and len(cats) != len(declared_cat):
                _record_failure(
                    findings,
                    errors,
                    code=PipelineErrorCode.INVALID_PARAMETER,
                    field_path=f"{fpath}.params.categories",
                    component_id=step.component_id,
                    message=(
                        "encoder_ordinal 'categories' length must match number of "
                        f"categorical columns ({len(declared_cat)})"
                    ),
                )

    seen_cat_roles: list[ComponentRole] = [m.role for m in cat_metas]
    if len(set(seen_cat_roles)) != len(seen_cat_roles):
        _record_failure(
            findings,
            errors,
            code=PipelineErrorCode.COMPATIBILITY_FAILED,
            field_path="preprocessing.categorical_steps",
            message="Duplicate component roles in categorical_steps are not supported",
        )
    if (
        ComponentRole.ENCODER in seen_cat_roles
        and ComponentRole.CATEGORICAL_IMPUTER in seen_cat_roles
        and seen_cat_roles.index(ComponentRole.ENCODER)
        < seen_cat_roles.index(ComponentRole.CATEGORICAL_IMPUTER)
    ):
        _record_failure(
            findings,
            errors,
            code=PipelineErrorCode.COMPATIBILITY_FAILED,
            field_path="preprocessing.categorical_steps",
            message="Categorical imputation must precede encoding",
        )

    if declared_cat and ComponentRole.ENCODER not in seen_cat_roles:
        _record_failure(
            findings,
            errors,
            code=PipelineErrorCode.COMPATIBILITY_FAILED,
            field_path="preprocessing.categorical_steps",
            message=(
                "Categorical columns require an encoding component in categorical_steps "
                "(or preprocessing disabled only when no categorical columns exist)"
            ),
        )

    # Feature selection validation.
    if spec.preprocessing.feature_selection is not None:
        fs_step = spec.preprocessing.feature_selection
        fpath = "preprocessing.feature_selection"
        if not reg.has(fs_step.component_id):
            _record_failure(
                findings,
                errors,
                code=PipelineErrorCode.UNKNOWN_COMPONENT,
                field_path=fpath,
                component_id=fs_step.component_id,
                message=f"Unknown feature-selection component '{fs_step.component_id}'",
            )
        else:
            fs_meta = reg.get(fs_step.component_id)
            if fs_meta.role != ComponentRole.FEATURE_SELECTOR:
                _record_failure(
                    findings,
                    errors,
                    code=PipelineErrorCode.INVALID_ROLE,
                    field_path=fpath,
                    component_id=fs_step.component_id,
                    message=f"Component '{fs_step.component_id}' is not a feature selector",
                )
            else:
                _validate_component_params(
                    fs_meta, fs_step.params, field_path=fpath, findings=findings, errors=errors
                )
                _check_dependency(reg, fs_meta, field_path=fpath, findings=findings, errors=errors)
                if fs_step.component_id == "selector_select_k_best":
                    score_func = fs_step.params.get("score_func", "f_classif")
                    is_clf = spec.task_type in {
                        PipelineTaskType.BINARY_CLASSIFICATION,
                        PipelineTaskType.MULTICLASS_CLASSIFICATION,
                    }
                    if is_clf and score_func not in _CLASSIFICATION_SCORE_FUNCS:
                        _record_failure(
                            findings,
                            errors,
                            code=PipelineErrorCode.TASK_INCOMPATIBLE,
                            field_path=f"{fpath}.params.score_func",
                            component_id=fs_step.component_id,
                            message=(
                                f"score_func '{score_func}' is incompatible with classification"
                            ),
                        )
                    if not is_clf and score_func not in _REGRESSION_SCORE_FUNCS:
                        _record_failure(
                            findings,
                            errors,
                            code=PipelineErrorCode.TASK_INCOMPATIBLE,
                            field_path=f"{fpath}.params.score_func",
                            component_id=fs_step.component_id,
                            message=(
                                f"score_func '{score_func}' is incompatible with regression"
                            ),
                        )

    # 6. Estimator validation & cross-stage compatibility checks.
    est_meta: ComponentMetadata | None = None
    est_path = "estimator"
    if not reg.has(spec.estimator.component_id):
        _record_failure(
            findings,
            errors,
            code=PipelineErrorCode.UNKNOWN_COMPONENT,
            field_path=est_path,
            component_id=spec.estimator.component_id,
            message=f"Unknown estimator component '{spec.estimator.component_id}'",
        )
    else:
        est_meta = reg.get(spec.estimator.component_id)
        if est_meta.role != ComponentRole.ESTIMATOR:
            _record_failure(
                findings,
                errors,
                code=PipelineErrorCode.INVALID_ROLE,
                field_path=est_path,
                component_id=spec.estimator.component_id,
                message=f"Component '{spec.estimator.component_id}' is not an estimator",
            )
            est_meta = None
        else:
            if spec.task_type not in est_meta.supported_tasks:
                _record_failure(
                    findings,
                    errors,
                    code=PipelineErrorCode.TASK_INCOMPATIBLE,
                    field_path=est_path,
                    component_id=spec.estimator.component_id,
                    message=(
                        f"Estimator '{spec.estimator.component_id}' does not support task "
                        f"'{spec.task_type.value}'"
                    ),
                )
            _validate_component_params(
                est_meta,
                spec.estimator.params,
                field_path=est_path,
                findings=findings,
                errors=errors,
            )
            _check_dependency(reg, est_meta, field_path=est_path, findings=findings, errors=errors)

    # Cross-stage sparse/dense & missing-value compatibility.
    if est_meta is not None:
        has_num_missing = any(
            (missing_info_map.get(col) is not None and missing_info_map[col].missing_count > 0)
            for col in declared_num
        )
        has_cat_missing = any(
            (missing_info_map.get(col) is not None and missing_info_map[col].missing_count > 0)
            for col in declared_cat
        )
        if (
            est_meta.requires_no_missing
            and has_num_missing
            and ComponentRole.NUMERICAL_IMPUTER not in seen_num_roles
        ):
            _record_failure(
                findings,
                errors,
                code=PipelineErrorCode.COMPATIBILITY_FAILED,
                field_path="preprocessing.numerical_steps",
                component_id=est_meta.component_id,
                message=(
                    f"Estimator '{est_meta.component_id}' requires numerical imputation when "
                    "numerical columns have missing values"
                ),
            )
        if has_cat_missing and ComponentRole.CATEGORICAL_IMPUTER not in seen_cat_roles:
            _record_failure(
                findings,
                errors,
                code=PipelineErrorCode.COMPATIBILITY_FAILED,
                field_path="preprocessing.categorical_steps",
                component_id=est_meta.component_id,
                message="Categorical columns with missing values require categorical imputation",
            )
        if not spec.preprocessing.enabled and declared_cat:
            _record_failure(
                findings,
                errors,
                code=PipelineErrorCode.COMPATIBILITY_FAILED,
                field_path="preprocessing.enabled",
                message="Preprocessing cannot be disabled when categorical columns are present",
            )
        for step in spec.preprocessing.categorical_steps:
            if (
                step.component_id == "encoder_onehot"
                and step.params.get("sparse_output") is True
                and est_meta.requires_dense_input
            ):
                _record_failure(
                    findings,
                    errors,
                    code=PipelineErrorCode.COMPATIBILITY_FAILED,
                    field_path="preprocessing.categorical_steps",
                    component_id=est_meta.component_id,
                    message=(
                        f"Estimator '{est_meta.component_id}' requires dense input and cannot "
                        "consume sparse OneHotEncoder output"
                    ),
                )

    valid = len(errors) == 0
    provenance = (
        PipelineProvenanceSnapshot(
            schema_version=spec.spec_version,
            registry_version=reg.registry_version,
            dependency_versions=reg.dependency_versions(),
            canonical_config_json=spec.canonical_json(),
            config_hash=spec.config_hash(),
            random_state=spec.random_state,
            component_ids=spec.referenced_component_ids(),
        )
        if valid
        else None
    )
    return SpecValidationResult(
        valid=valid,
        candidate_id=spec.candidate_id,
        schema_version=spec.spec_version,
        registry_version=reg.registry_version,
        findings=tuple(findings),
        errors=tuple(errors),
        provenance=provenance,
    )
