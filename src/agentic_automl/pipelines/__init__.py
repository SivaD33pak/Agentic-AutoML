"""Section 05 Pipeline Specification, Dynamic Preprocessing, and Assembly (P1, P2, P3).

- P1 (XIV-64–XIV-68): Versioned structured specifications, curated allowlisted component
  registry, deterministic compatibility validation, and search/provenance metadata.
- P2 (XIV-69–XIV-73): Schema-driven column mapping, unfitted ColumnTransformer construction,
  and optional post-transform feature selection.
- P3 (XIV-74–XIV-78): Complete unfitted sklearn Pipeline assembly with fresh estimator
  instances and canonical candidate provenance for P4/M1 consumption.
"""

from agentic_automl.pipelines.assembly import (
    AssembledPipelineArtifact,
    AssemblyStatus,
    PipelineAssemblyMetadata,
    assemble_model_pipeline,
    build_and_assemble_pipeline,
    instantiate_estimator,
)
from agentic_automl.pipelines.errors import (
    PipelineError,
    PipelineErrorCode,
    make_pipeline_error,
)
from agentic_automl.pipelines.preprocessing import (
    AppliedComponentConfig,
    ColumnBranchMapping,
    ConstructionStatus,
    PreprocessingArtifact,
    PreprocessingConstructionResult,
    build_column_transformer,
    build_preprocessor,
    map_dataset_columns,
)
from agentic_automl.pipelines.registry import (
    ComponentMetadata,
    ComponentRegistry,
    ParameterSearchSpace,
    ParameterSpec,
    get_default_registry,
)
from agentic_automl.pipelines.schemas import (
    PIPELINE_SCHEMA_VERSION,
    REGISTRY_VERSION,
    SUPPORTED_PIPELINE_SCHEMA_VERSIONS,
    ColumnGroupSpec,
    ComponentCategory,
    ComponentRole,
    EstimatorSpec,
    ParameterValueType,
    PipelineProvenanceSnapshot,
    PipelineSpecification,
    PipelineTaskType,
    PreprocessingSpec,
    SearchSpaceKind,
    SpecValidationResult,
    StepSpec,
    ValidationFinding,
    ValidationSeverity,
)
from agentic_automl.pipelines.validation import validate_pipeline_specification

__all__ = [
    "PIPELINE_SCHEMA_VERSION",
    "REGISTRY_VERSION",
    "SUPPORTED_PIPELINE_SCHEMA_VERSIONS",
    "AppliedComponentConfig",
    "AssembledPipelineArtifact",
    "AssemblyStatus",
    "ColumnBranchMapping",
    "ColumnGroupSpec",
    "ComponentCategory",
    "ComponentMetadata",
    "ComponentRegistry",
    "ComponentRole",
    "ConstructionStatus",
    "EstimatorSpec",
    "ParameterSearchSpace",
    "ParameterSpec",
    "ParameterValueType",
    "PipelineAssemblyMetadata",
    "PipelineError",
    "PipelineErrorCode",
    "PipelineProvenanceSnapshot",
    "PipelineSpecification",
    "PipelineTaskType",
    "PreprocessingArtifact",
    "PreprocessingConstructionResult",
    "PreprocessingSpec",
    "SearchSpaceKind",
    "SpecValidationResult",
    "StepSpec",
    "ValidationFinding",
    "ValidationSeverity",
    "assemble_model_pipeline",
    "build_and_assemble_pipeline",
    "build_column_transformer",
    "build_preprocessor",
    "get_default_registry",
    "instantiate_estimator",
    "make_pipeline_error",
    "map_dataset_columns",
    "validate_pipeline_specification",
]
