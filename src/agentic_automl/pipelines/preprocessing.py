"""P2.1-P2.4 — Dataset-aware dynamic preprocessing construction (unfitted only)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from agentic_automl.contracts import (
    CandidateId,
    ContractMetadata,
    DatasetReference,
    ErrorCategory,
    ErrorInfo,
    RunId,
    TaskId,
)
from agentic_automl.data import (
    DatasetProfile,
    LogicalColumnType,
    TaskUnderstandingAssessment,
)
from agentic_automl.pipelines.errors import (
    PipelineError,
    PipelineErrorCode,
    make_pipeline_error,
)
from agentic_automl.pipelines.registry import ComponentRegistry, get_default_registry
from agentic_automl.pipelines.schemas import PipelineSpecification
from agentic_automl.pipelines.validation import validate_pipeline_specification
from agentic_automl.storage import sha256_bytes

_NUMERICAL_TYPES = frozenset(
    {LogicalColumnType.INTEGER, LogicalColumnType.FLOAT, LogicalColumnType.BOOLEAN}
)
_CATEGORICAL_TYPES = frozenset(
    {
        LogicalColumnType.CATEGORICAL,
        LogicalColumnType.BOOLEAN,
        LogicalColumnType.TEXT_LIKE,
        LogicalColumnType.DATE_LIKE,
    }
)


class ConstructionStatus(StrEnum):
    """Explicit P2 preprocessing construction outcome."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"


class ColumnBranchMapping(BaseModel):
    """Verified D2-grounded mapping of dataset columns into preprocessing branches (P2.1)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    numerical_columns: tuple[str, ...] = ()
    categorical_columns: tuple[str, ...] = ()
    target_column: str = Field(min_length=1, max_length=256)
    column_types: dict[str, LogicalColumnType] = Field(default_factory=dict)


class AppliedComponentConfig(BaseModel):
    """Provenance record for a constructed preprocessing component."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    component_id: str = Field(min_length=2, max_length=64)
    role: str = Field(min_length=2, max_length=64)
    applied_params: dict[str, Any] = Field(default_factory=dict)


class PreprocessingConstructionResult(BaseModel):
    """F3-composed typed construction result owned by P2 (P2.4)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(
            schema_name="p2.preprocessing_result",
            producer="P2",
        )
    )
    status: ConstructionStatus
    candidate_id: CandidateId
    run_id: RunId | None = None
    task_id: TaskId | None = None
    dataset_reference: DatasetReference
    preprocessing_enabled: bool
    column_mapping: ColumnBranchMapping | None = None
    numerical_steps_applied: tuple[AppliedComponentConfig, ...] = ()
    categorical_steps_applied: tuple[AppliedComponentConfig, ...] = ()
    feature_selection_applied: AppliedComponentConfig | None = None
    schema_version: str = Field(min_length=1, max_length=32)
    registry_version: str = Field(min_length=1, max_length=32)
    spec_config_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    preprocessing_config_hash: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    errors: tuple[ErrorInfo, ...] = ()

    @model_validator(mode="after")
    def _validate_status_invariants(self) -> PreprocessingConstructionResult:
        if self.metadata.schema_name != "p2.preprocessing_result":
            raise ValueError(
                "PreprocessingConstructionResult metadata.schema_name must be "
                "'p2.preprocessing_result'"
            )
        if self.status == ConstructionStatus.SUCCEEDED:
            if self.column_mapping is None or self.preprocessing_config_hash is None:
                raise ValueError(
                    "Succeeded PreprocessingConstructionResult requires column_mapping and "
                    "preprocessing_config_hash"
                )
        elif not self.errors:
            raise ValueError("Failed PreprocessingConstructionResult must include errors")
        return self


@dataclass(frozen=True)
class PreprocessingArtifact:
    """In-memory P2 output pairing the unfitted sklearn preprocessor with its typed result."""

    preprocessor: ColumnTransformer | Pipeline | None
    result: PreprocessingConstructionResult


def map_dataset_columns(
    spec: PipelineSpecification,
    profile: DatasetProfile,
) -> ColumnBranchMapping:
    """Resolve and strictly verify D2 dataset columns against P1 feature-group declarations."""
    profile_cols = {col.column_name: col for col in profile.columns}
    target = spec.target_column
    if target != profile.confirmed_target_column or target not in profile_cols:
        raise PipelineError(
            make_pipeline_error(
                PipelineErrorCode.COLUMN_MAPPING_FAILED,
                "Target column does not match D2 confirmed target schema",
                category=ErrorCategory.VALIDATION,
                producer="P2",
            )
        )

    expected_features = {
        col.column_name for col in profile.columns if col.column_name != target
    }
    num_cols = spec.columns.numerical_columns
    cat_cols = spec.columns.categorical_columns
    declared = set(num_cols) | set(cat_cols)

    if len(set(num_cols)) != len(num_cols) or len(set(cat_cols)) != len(cat_cols):
        raise PipelineError(
            make_pipeline_error(
                PipelineErrorCode.COLUMN_MAPPING_FAILED,
                "Duplicate column assignments detected in feature specification",
                category=ErrorCategory.VALIDATION,
                producer="P2",
            )
        )
    if set(num_cols) & set(cat_cols):
        raise PipelineError(
            make_pipeline_error(
                PipelineErrorCode.COLUMN_MAPPING_FAILED,
                "Conflicting column assigned to both numerical and categorical branches",
                category=ErrorCategory.VALIDATION,
                producer="P2",
            )
        )

    missing_in_dataset = declared - expected_features
    if missing_in_dataset:
        raise PipelineError(
            make_pipeline_error(
                PipelineErrorCode.COLUMN_MAPPING_FAILED,
                f"Specification references {len(missing_in_dataset)} missing or target column(s)",
                category=ErrorCategory.VALIDATION,
                producer="P2",
                details={"missing_count": len(missing_in_dataset)},
            )
        )

    unmapped = expected_features - declared
    if unmapped:
        raise PipelineError(
            make_pipeline_error(
                PipelineErrorCode.UNMAPPED_COLUMNS,
                f"Unmapped dataset feature columns rejected ({len(unmapped)} unmapped)",
                category=ErrorCategory.VALIDATION,
                producer="P2",
                details={"unmapped_count": len(unmapped)},
            )
        )

    col_types: dict[str, LogicalColumnType] = {}
    for col in num_cols:
        ltype = profile_cols[col].logical_type
        if ltype not in _NUMERICAL_TYPES:
            raise PipelineError(
                make_pipeline_error(
                    PipelineErrorCode.COLUMN_MAPPING_FAILED,
                    f"Numerical branch column has incompatible D2 type '{ltype.value}'",
                    category=ErrorCategory.VALIDATION,
                    producer="P2",
                    details={"logical_type": ltype.value},
                )
            )
        col_types[col] = ltype

    for col in cat_cols:
        ltype = profile_cols[col].logical_type
        if ltype not in _CATEGORICAL_TYPES:
            raise PipelineError(
                make_pipeline_error(
                    PipelineErrorCode.COLUMN_MAPPING_FAILED,
                    f"Categorical branch column has incompatible D2 type '{ltype.value}'",
                    category=ErrorCategory.VALIDATION,
                    producer="P2",
                    details={"logical_type": ltype.value},
                )
            )
        col_types[col] = ltype

    return ColumnBranchMapping(
        numerical_columns=num_cols,
        categorical_columns=cat_cols,
        target_column=target,
        column_types=col_types,
    )


def build_column_transformer(
    spec: PipelineSpecification,
    mapping: ColumnBranchMapping,
    registry: ComponentRegistry,
) -> tuple[
    ColumnTransformer,
    tuple[AppliedComponentConfig, ...],
    tuple[AppliedComponentConfig, ...],
]:
    """Build unfitted numerical/categorical branches and compose a ColumnTransformer (P2.2)."""
    transformers: list[tuple[str, Any, list[str]]] = []
    num_applied: list[AppliedComponentConfig] = []
    cat_applied: list[AppliedComponentConfig] = []

    if mapping.numerical_columns:
        num_steps: list[tuple[str, Any]] = []
        for idx, step in enumerate(spec.preprocessing.numerical_steps):
            meta = registry.get(step.component_id)
            instance, applied = registry.create_component_instance(
                step.component_id,
                step.params,
                random_state=spec.random_state,
            )
            num_steps.append((f"{meta.role.value}_{idx}", instance))
            num_applied.append(
                AppliedComponentConfig(
                    component_id=step.component_id,
                    role=meta.role.value,
                    applied_params=applied,
                )
            )
        num_branch: Any = Pipeline(num_steps) if num_steps else "passthrough"
        transformers.append(("numerical", num_branch, list(mapping.numerical_columns)))

    if mapping.categorical_columns:
        cat_steps: list[tuple[str, Any]] = []
        for idx, step in enumerate(spec.preprocessing.categorical_steps):
            if step.component_id == "encoder_ordinal" and "categories" not in step.params:
                raise PipelineError(
                    make_pipeline_error(
                        PipelineErrorCode.ORDINAL_ORDER_REQUIRED,
                        "OrdinalEncoder requires explicitly declared category ordering",
                        category=ErrorCategory.VALIDATION,
                        producer="P2",
                    )
                )
            meta = registry.get(step.component_id)
            instance, applied = registry.create_component_instance(
                step.component_id,
                step.params,
                random_state=spec.random_state,
            )
            cat_steps.append((f"{meta.role.value}_{idx}", instance))
            cat_applied.append(
                AppliedComponentConfig(
                    component_id=step.component_id,
                    role=meta.role.value,
                    applied_params=applied,
                )
            )
        cat_branch: Any = Pipeline(cat_steps) if cat_steps else "passthrough"
        transformers.append(("categorical", cat_branch, list(mapping.categorical_columns)))

    column_transformer = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return column_transformer, tuple(num_applied), tuple(cat_applied)


def _compute_preprocessing_hash(
    *,
    spec: PipelineSpecification,
    mapping: ColumnBranchMapping,
    num_applied: tuple[AppliedComponentConfig, ...],
    cat_applied: tuple[AppliedComponentConfig, ...],
    fs_applied: AppliedComponentConfig | None,
) -> str:
    payload = {
        "schema_version": spec.spec_version,
        "registry_version": spec.registry_version,
        "preprocessing_enabled": spec.preprocessing.enabled,
        "numerical_columns": list(mapping.numerical_columns),
        "categorical_columns": list(mapping.categorical_columns),
        "numerical_steps": [item.model_dump(mode="json") for item in num_applied],
        "categorical_steps": [item.model_dump(mode="json") for item in cat_applied],
        "feature_selection": (
            fs_applied.model_dump(mode="json") if fs_applied is not None else None
        ),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return sha256_bytes(encoded).digest


def build_preprocessor(
    spec: PipelineSpecification,
    *,
    dataset_profile: DatasetProfile,
    task_assessment: TaskUnderstandingAssessment,
    registry: ComponentRegistry | None = None,
) -> PreprocessingArtifact:
    """Deterministically build an unfitted sklearn preprocessing object from validated P1/D2/D3."""
    reg = registry if registry is not None else get_default_registry()
    spec_hash = spec.config_hash()

    validation = validate_pipeline_specification(
        spec,
        dataset_profile=dataset_profile,
        task_assessment=task_assessment,
        registry=reg,
    )
    if not validation.valid:
        return PreprocessingArtifact(
            preprocessor=None,
            result=PreprocessingConstructionResult(
                status=ConstructionStatus.FAILED,
                candidate_id=spec.candidate_id,
                run_id=spec.run_id,
                task_id=spec.task_id,
                dataset_reference=spec.dataset_reference,
                preprocessing_enabled=spec.preprocessing.enabled,
                schema_version=spec.spec_version,
                registry_version=reg.registry_version,
                spec_config_hash=spec_hash,
                errors=validation.errors,
            ),
        )

    try:
        mapping = map_dataset_columns(spec, dataset_profile)
        if not spec.preprocessing.enabled:
            prep_hash = _compute_preprocessing_hash(
                spec=spec,
                mapping=mapping,
                num_applied=(),
                cat_applied=(),
                fs_applied=None,
            )
            return PreprocessingArtifact(
                preprocessor=None,
                result=PreprocessingConstructionResult(
                    status=ConstructionStatus.SUCCEEDED,
                    candidate_id=spec.candidate_id,
                    run_id=spec.run_id,
                    task_id=spec.task_id,
                    dataset_reference=spec.dataset_reference,
                    preprocessing_enabled=False,
                    column_mapping=mapping,
                    schema_version=spec.spec_version,
                    registry_version=reg.registry_version,
                    spec_config_hash=spec_hash,
                    preprocessing_config_hash=prep_hash,
                ),
            )

        column_transformer, num_applied, cat_applied = build_column_transformer(
            spec, mapping, reg
        )
        fs_applied: AppliedComponentConfig | None = None
        preprocessor: ColumnTransformer | Pipeline = column_transformer
        if spec.preprocessing.feature_selection is not None:
            fs_spec = spec.preprocessing.feature_selection
            fs_meta = reg.get(fs_spec.component_id)
            fs_instance, applied = reg.create_component_instance(
                fs_spec.component_id,
                fs_spec.params,
                random_state=spec.random_state,
            )
            fs_applied = AppliedComponentConfig(
                component_id=fs_spec.component_id,
                role=fs_meta.role.value,
                applied_params=applied,
            )
            preprocessor = Pipeline(
                [
                    ("column_transformer", column_transformer),
                    ("feature_selection", fs_instance),
                ]
            )

        prep_hash = _compute_preprocessing_hash(
            spec=spec,
            mapping=mapping,
            num_applied=num_applied,
            cat_applied=cat_applied,
            fs_applied=fs_applied,
        )
        return PreprocessingArtifact(
            preprocessor=preprocessor,
            result=PreprocessingConstructionResult(
                status=ConstructionStatus.SUCCEEDED,
                candidate_id=spec.candidate_id,
                run_id=spec.run_id,
                task_id=spec.task_id,
                dataset_reference=spec.dataset_reference,
                preprocessing_enabled=True,
                column_mapping=mapping,
                numerical_steps_applied=num_applied,
                categorical_steps_applied=cat_applied,
                feature_selection_applied=fs_applied,
                schema_version=spec.spec_version,
                registry_version=reg.registry_version,
                spec_config_hash=spec_hash,
                preprocessing_config_hash=prep_hash,
            ),
        )
    except PipelineError as exc:
        return PreprocessingArtifact(
            preprocessor=None,
            result=PreprocessingConstructionResult(
                status=ConstructionStatus.FAILED,
                candidate_id=spec.candidate_id,
                run_id=spec.run_id,
                task_id=spec.task_id,
                dataset_reference=spec.dataset_reference,
                preprocessing_enabled=spec.preprocessing.enabled,
                schema_version=spec.spec_version,
                registry_version=reg.registry_version,
                spec_config_hash=spec_hash,
                errors=(exc.error_info,),
            ),
        )
    except Exception as exc:
        err = make_pipeline_error(
            PipelineErrorCode.CONSTRUCTION_FAILED,
            f"Unexpected preprocessing construction failure: {type(exc).__name__}",
            category=ErrorCategory.EXECUTION,
            producer="P2",
        )
        return PreprocessingArtifact(
            preprocessor=None,
            result=PreprocessingConstructionResult(
                status=ConstructionStatus.FAILED,
                candidate_id=spec.candidate_id,
                run_id=spec.run_id,
                task_id=spec.task_id,
                dataset_reference=spec.dataset_reference,
                preprocessing_enabled=spec.preprocessing.enabled,
                schema_version=spec.spec_version,
                registry_version=reg.registry_version,
                spec_config_hash=spec_hash,
                errors=(err,),
            ),
        )
