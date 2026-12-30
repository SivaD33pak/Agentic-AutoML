"""P1.1 — Versioned structured pipeline specification contracts."""

from __future__ import annotations

import json
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agentic_automl.contracts import (
    CandidateId,
    ContractMetadata,
    DatasetReference,
    ErrorInfo,
    RunId,
    TaskId,
)
from agentic_automl.storage import sha256_bytes

PIPELINE_SCHEMA_VERSION = "1.0"
SUPPORTED_PIPELINE_SCHEMA_VERSIONS: frozenset[str] = frozenset({PIPELINE_SCHEMA_VERSION})
REGISTRY_VERSION = "p1-1.0"

JsonScalar = str | int | float | bool | None
ParamValue = JsonScalar | list[Any]


class PipelineTaskType(StrEnum):
    """Supported MVP supervised tabular task types for pipeline specifications."""

    BINARY_CLASSIFICATION = "binary_classification"
    MULTICLASS_CLASSIFICATION = "multiclass_classification"
    REGRESSION = "regression"


class ComponentRole(StrEnum):
    """Permitted pipeline component roles in sequential column-aware pipelines."""

    NUMERICAL_IMPUTER = "numerical_imputer"
    CATEGORICAL_IMPUTER = "categorical_imputer"
    SCALER = "scaler"
    ENCODER = "encoder"
    FEATURE_SELECTOR = "feature_selector"
    ESTIMATOR = "estimator"


class ComponentCategory(StrEnum):
    """Catalogue categories matching P1 Section 5."""

    NUMERICAL_IMPUTATION = "numerical_imputation"
    CATEGORICAL_IMPUTATION = "categorical_imputation"
    ENCODING = "encoding"
    SCALING = "scaling"
    FEATURE_SELECTION = "feature_selection"
    CLASSIFICATION_ESTIMATOR = "classification_estimator"
    REGRESSION_ESTIMATOR = "regression_estimator"


class ParameterValueType(StrEnum):
    """Supported parameter value kinds in curated registry metadata."""

    INT = "int"
    FLOAT = "float"
    BOOL = "bool"
    STRING = "string"
    ENUM = "enum"
    STRING_LIST_LIST = "string_list_list"


class SearchSpaceKind(StrEnum):
    """Search-space metadata kinds exposed to M2 without owning HPO strategy."""

    INT_UNIFORM = "int_uniform"
    FLOAT_UNIFORM = "float_uniform"
    FLOAT_LOG_UNIFORM = "float_log_uniform"
    CATEGORICAL = "categorical"


class ValidationSeverity(StrEnum):
    """Severity of P1 specification validation findings."""

    ERROR = "error"
    WARNING = "warning"


def _validate_json_param_value(value: Any, *, depth: int = 0) -> Any:
    """Validate that parameter values are pure JSON primitives or bounded nested lists."""
    if depth > 3:
        raise ValueError("Parameter nesting depth exceeds allowed bound (3)")
    if callable(value):
        raise ValueError("Callable parameter values are prohibited")
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_validate_json_param_value(item, depth=depth + 1) for item in value]
    raise ValueError(
        f"Unsupported parameter value type '{type(value).__name__}'; "
        "only JSON primitives and lists are permitted"
    )


def _normalize_param_mapping(params: Mapping[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for raw_key in sorted(params.keys()):
        key = str(raw_key).strip()
        if not key:
            raise ValueError("Parameter name must not be empty")
        cleaned[key] = _validate_json_param_value(params[raw_key])
    return cleaned


class StepSpec(BaseModel):
    """Structured specification for one preprocessing or feature-selection step."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    component_id: str = Field(min_length=2, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("params", mode="before")
    @classmethod
    def _validate_params(cls, value: Any) -> dict[str, Any]:
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise ValueError("StepSpec.params must be a mapping")
        return _normalize_param_mapping(value)


class ColumnGroupSpec(BaseModel):
    """Explicit column assignments for numerical and categorical preprocessing branches."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    numerical_columns: tuple[str, ...] = ()
    categorical_columns: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _validate_column_groups(self) -> ColumnGroupSpec:
        for group_name, cols in (
            ("numerical_columns", self.numerical_columns),
            ("categorical_columns", self.categorical_columns),
        ):
            seen: set[str] = set()
            for col in cols:
                if not col or not col.strip():
                    raise ValueError(f"{group_name} must not contain empty column names")
                if col in seen:
                    raise ValueError(f"{group_name} contains duplicate column '{col}'")
                seen.add(col)

        overlap = set(self.numerical_columns) & set(self.categorical_columns)
        if overlap:
            raise ValueError(
                "Columns cannot appear in both numerical_columns and categorical_columns "
                f"(overlap count={len(overlap)})"
            )
        if not self.numerical_columns and not self.categorical_columns:
            raise ValueError("At least one feature column must be assigned")
        return self


class PreprocessingSpec(BaseModel):
    """Sequential, column-aware preprocessing configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = True
    numerical_steps: tuple[StepSpec, ...] = ()
    categorical_steps: tuple[StepSpec, ...] = ()
    feature_selection: StepSpec | None = None

    @model_validator(mode="after")
    def _validate_preprocessing_shape(self) -> PreprocessingSpec:
        if not self.enabled and (
            self.numerical_steps or self.categorical_steps or self.feature_selection is not None
        ):
            raise ValueError(
                "Disabled preprocessing cannot declare numerical_steps, categorical_steps, "
                "or feature_selection"
            )
        return self


class EstimatorSpec(BaseModel):
    """Structured specification for the single pipeline estimator."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    component_id: str = Field(min_length=2, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("params", mode="before")
    @classmethod
    def _validate_params(cls, value: Any) -> dict[str, Any]:
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise ValueError("EstimatorSpec.params must be a mapping")
        return _normalize_param_mapping(value)


class PipelineSpecification(BaseModel):
    """F3-composed, versioned sequential tabular pipeline specification (P1.1)."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(
            schema_name="p1.pipeline_specification",
            producer="P1",
        )
    )
    spec_version: str = Field(default=PIPELINE_SCHEMA_VERSION, min_length=1, max_length=32)
    registry_version: str = Field(default=REGISTRY_VERSION, min_length=1, max_length=32)
    candidate_id: CandidateId
    run_id: RunId | None = None
    task_id: TaskId | None = None
    dataset_reference: DatasetReference
    target_column: str = Field(min_length=1, max_length=256)
    task_type: PipelineTaskType
    columns: ColumnGroupSpec
    preprocessing: PreprocessingSpec = Field(default_factory=PreprocessingSpec)
    estimator: EstimatorSpec
    random_state: int | None = Field(default=42, ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def _validate_spec_invariants(self) -> PipelineSpecification:
        if self.metadata.schema_name != "p1.pipeline_specification":
            raise ValueError(
                "PipelineSpecification metadata.schema_name must be 'p1.pipeline_specification'"
            )
        all_features = set(self.columns.numerical_columns) | set(
            self.columns.categorical_columns
        )
        if self.target_column in all_features:
            raise ValueError("target_column must not appear in feature column groups")
        return self

    def canonical_config_dict(self) -> dict[str, Any]:
        """Return a deterministic, timestamp-free configuration dictionary for hashing."""
        return {
            "spec_version": self.spec_version,
            "registry_version": self.registry_version,
            "dataset_id": self.dataset_reference.dataset_id,
            "dataset_version": self.dataset_reference.dataset_version,
            "fingerprint_sha256": self.dataset_reference.fingerprint_sha256,
            "target_column": self.target_column,
            "task_type": self.task_type.value,
            "columns": {
                "numerical_columns": list(self.columns.numerical_columns),
                "categorical_columns": list(self.columns.categorical_columns),
            },
            "preprocessing": {
                "enabled": self.preprocessing.enabled,
                "numerical_steps": [
                    {"component_id": s.component_id, "params": s.params}
                    for s in self.preprocessing.numerical_steps
                ],
                "categorical_steps": [
                    {"component_id": s.component_id, "params": s.params}
                    for s in self.preprocessing.categorical_steps
                ],
                "feature_selection": (
                    {
                        "component_id": self.preprocessing.feature_selection.component_id,
                        "params": self.preprocessing.feature_selection.params,
                    }
                    if self.preprocessing.feature_selection is not None
                    else None
                ),
            },
            "estimator": {
                "component_id": self.estimator.component_id,
                "params": self.estimator.params,
            },
            "random_state": self.random_state,
        }

    def canonical_json(self) -> str:
        """Return canonical sorted-key JSON representation of the pipeline configuration."""
        return json.dumps(
            self.canonical_config_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )

    def config_hash(self) -> str:
        """Return deterministic SHA-256 hex digest of the canonical configuration."""
        return sha256_bytes(self.canonical_json().encode("utf-8")).digest

    def referenced_component_ids(self) -> tuple[str, ...]:
        """Return ordered tuple of all component IDs referenced by this specification."""
        ids: list[str] = [s.component_id for s in self.preprocessing.numerical_steps]
        ids.extend(s.component_id for s in self.preprocessing.categorical_steps)
        if self.preprocessing.feature_selection is not None:
            ids.append(self.preprocessing.feature_selection.component_id)
        ids.append(self.estimator.component_id)
        return tuple(ids)


class PipelineProvenanceSnapshot(BaseModel):
    """Canonical versioning and dependency provenance captured on validated specifications."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(min_length=1, max_length=32)
    registry_version: str = Field(min_length=1, max_length=32)
    dependency_versions: dict[str, str] = Field(default_factory=dict)
    canonical_config_json: str = Field(min_length=2)
    config_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    random_state: int | None = Field(default=None, ge=0, le=2**31 - 1)
    component_ids: tuple[str, ...] = Field(min_length=1)


class ValidationFinding(BaseModel):
    """Structured finding explaining a P1 specification validation failure or warning."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str = Field(min_length=3, max_length=64)
    severity: ValidationSeverity
    field_path: str = Field(min_length=1, max_length=128)
    component_id: str | None = Field(default=None, max_length=64)
    message: str = Field(min_length=1, max_length=512)


class SpecValidationResult(BaseModel):
    """F3-composed deterministic validation outcome for a PipelineSpecification (P1.3)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(
            schema_name="p1.spec_validation_result",
            producer="P1",
        )
    )
    valid: bool
    candidate_id: CandidateId
    schema_version: str = Field(min_length=1, max_length=32)
    registry_version: str = Field(min_length=1, max_length=32)
    findings: tuple[ValidationFinding, ...] = ()
    errors: tuple[ErrorInfo, ...] = ()
    provenance: PipelineProvenanceSnapshot | None = None

    @model_validator(mode="after")
    def _validate_result_invariants(self) -> SpecValidationResult:
        if self.metadata.schema_name != "p1.spec_validation_result":
            raise ValueError(
                "SpecValidationResult metadata.schema_name must be 'p1.spec_validation_result'"
            )
        if self.valid and self.provenance is None:
            raise ValueError("Valid SpecValidationResult must carry provenance")
        if not self.valid and not self.errors:
            raise ValueError("Invalid SpecValidationResult must carry at least one ErrorInfo")
        return self
