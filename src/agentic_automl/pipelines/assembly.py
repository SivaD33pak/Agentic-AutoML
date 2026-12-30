"""P3.1-P3.4 — Deterministic assembly of complete unfitted sklearn pipelines."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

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
    PlanningReadiness,
    TaskUnderstandingAssessment,
)
from agentic_automl.pipelines.errors import (
    PipelineError,
    PipelineErrorCode,
    make_pipeline_error,
)
from agentic_automl.pipelines.preprocessing import (
    ConstructionStatus,
    PreprocessingArtifact,
    PreprocessingConstructionResult,
    build_preprocessor,
)
from agentic_automl.pipelines.registry import ComponentRegistry, get_default_registry
from agentic_automl.pipelines.schemas import (
    ComponentRole,
    EstimatorSpec,
    PipelineSpecification,
    PipelineTaskType,
)
from agentic_automl.pipelines.validation import validate_pipeline_specification
from agentic_automl.storage import sha256_bytes


class AssemblyStatus(StrEnum):
    """Explicit P3 pipeline assembly status."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"


class PipelineAssemblyMetadata(BaseModel):
    """F3-composed typed assembly result & P4 handoff metadata owned by P3 (P3.4)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(
            schema_name="p3.pipeline_assembly_result",
            producer="P3",
        )
    )
    status: AssemblyStatus
    candidate_id: CandidateId
    run_id: RunId | None = None
    task_id: TaskId | None = None
    dataset_reference: DatasetReference
    task_type: PipelineTaskType
    preprocessing_enabled: bool
    passthrough_used: bool
    estimator_id: str = Field(min_length=2, max_length=64)
    estimator_params: dict[str, Any] = Field(default_factory=dict)
    preprocessing_config_hash: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    spec_version: str = Field(min_length=1, max_length=32)
    registry_version: str = Field(min_length=1, max_length=32)
    dependency_versions: dict[str, str] = Field(default_factory=dict)
    full_config_hash: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    random_state: int | None = Field(default=None, ge=0, le=2**31 - 1)
    diagnostics: tuple[str, ...] = ()
    errors: tuple[ErrorInfo, ...] = ()

    @model_validator(mode="after")
    def _validate_assembly_invariants(self) -> PipelineAssemblyMetadata:
        if self.metadata.schema_name != "p3.pipeline_assembly_result":
            raise ValueError(
                "PipelineAssemblyMetadata metadata.schema_name must be "
                "'p3.pipeline_assembly_result'"
            )
        if self.status == AssemblyStatus.SUCCEEDED:
            if self.full_config_hash is None or self.preprocessing_config_hash is None:
                raise ValueError(
                    "Succeeded PipelineAssemblyMetadata requires full_config_hash and "
                    "preprocessing_config_hash"
                )
        elif not self.errors:
            raise ValueError("Failed PipelineAssemblyMetadata must include errors")
        return self


@dataclass(frozen=True)
class AssembledPipelineArtifact:
    """Complete P3 output pairing the unfitted sklearn Pipeline with typed metadata."""

    pipeline: Pipeline | None
    result: PipelineAssemblyMetadata
    spec: PipelineSpecification
    preprocessing_result: PreprocessingConstructionResult


def _is_estimator_fitted(estimator: Any) -> bool:
    """Return True if an estimator or transformer exhibits fitted state."""
    if estimator == "passthrough":
        return False
    try:
        check_is_fitted(estimator)
        return True
    except NotFittedError:
        return False
    except Exception:
        return any(
            attr.endswith("_") and not attr.startswith("__")
            for attr in getattr(estimator, "__dict__", {})
        )


def instantiate_estimator(
    estimator_spec: EstimatorSpec,
    *,
    task_type: PipelineTaskType,
    random_state: int | None,
    registry: ComponentRegistry | None = None,
) -> tuple[BaseEstimator, dict[str, Any]]:
    """Resolve and instantiate a fresh P1-approved estimator with exact parameters (P3.1)."""
    reg = registry if registry is not None else get_default_registry()
    meta = reg.get(estimator_spec.component_id)
    if meta.role != ComponentRole.ESTIMATOR:
        raise PipelineError(
            make_pipeline_error(
                PipelineErrorCode.INVALID_ROLE,
                f"Component '{estimator_spec.component_id}' is not an estimator",
                category=ErrorCategory.VALIDATION,
                producer="P3",
                details={"component_id": estimator_spec.component_id},
            )
        )
    if task_type not in meta.supported_tasks:
        raise PipelineError(
            make_pipeline_error(
                PipelineErrorCode.TASK_INCOMPATIBLE,
                f"Estimator '{estimator_spec.component_id}' does not support '{task_type.value}'",
                category=ErrorCategory.VALIDATION,
                producer="P3",
                details={"component_id": estimator_spec.component_id, "task_type": task_type.value},
            )
        )
    dep_ok, installed = reg.check_dependency_available(estimator_spec.component_id)
    if not dep_ok:
        raise PipelineError(
            make_pipeline_error(
                PipelineErrorCode.ESTIMATOR_UNAVAILABLE,
                f"Required dependency for '{estimator_spec.component_id}' unavailable "
                f"({installed})",
                category=ErrorCategory.CONFIGURATION,
                producer="P3",
                details={"component_id": estimator_spec.component_id},
            )
        )
    instance, applied = reg.create_component_instance(
        estimator_spec.component_id,
        estimator_spec.params,
        random_state=random_state,
    )
    return instance, applied


def _compute_full_config_hash(
    *,
    spec: PipelineSpecification,
    preprocessing_hash: str,
    estimator_id: str,
    estimator_params: dict[str, Any],
    registry_version: str,
) -> str:
    payload = {
        "spec_version": spec.spec_version,
        "registry_version": registry_version,
        "spec_config_hash": spec.config_hash(),
        "preprocessing_config_hash": preprocessing_hash,
        "estimator_id": estimator_id,
        "estimator_params": estimator_params,
        "random_state": spec.random_state,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return sha256_bytes(encoded).digest


def _failure_assembly(
    *,
    spec: PipelineSpecification,
    prep_result: PreprocessingConstructionResult,
    registry_version: str,
    errors: tuple[ErrorInfo, ...],
) -> AssembledPipelineArtifact:
    return AssembledPipelineArtifact(
        pipeline=None,
        result=PipelineAssemblyMetadata(
            status=AssemblyStatus.FAILED,
            candidate_id=spec.candidate_id,
            run_id=spec.run_id,
            task_id=spec.task_id,
            dataset_reference=spec.dataset_reference,
            task_type=spec.task_type,
            preprocessing_enabled=spec.preprocessing.enabled,
            passthrough_used=not spec.preprocessing.enabled,
            estimator_id=spec.estimator.component_id,
            estimator_params=dict(spec.estimator.params),
            preprocessing_config_hash=prep_result.preprocessing_config_hash,
            spec_version=spec.spec_version,
            registry_version=registry_version,
            errors=errors,
        ),
        spec=spec,
        preprocessing_result=prep_result,
    )


def assemble_model_pipeline(
    spec: PipelineSpecification,
    *,
    preprocessing: PreprocessingArtifact,
    dataset_profile: DatasetProfile,
    task_assessment: TaskUnderstandingAssessment,
    registry: ComponentRegistry | None = None,
) -> AssembledPipelineArtifact:
    """Assemble a complete unfitted sklearn Pipeline from P1 spec and P2 preprocessing (P3)."""
    reg = registry if registry is not None else get_default_registry()
    prep_res = preprocessing.result

    # 1. Verify D3 readiness & P1 spec validity.
    if (
        not task_assessment.is_planning_ready
        or task_assessment.planning_readiness == PlanningReadiness.BLOCKED
    ):
        err = make_pipeline_error(
            PipelineErrorCode.TASK_NOT_READY,
            "D3 readiness is blocked; pipeline assembly cannot proceed",
            category=ErrorCategory.VALIDATION,
            producer="P3",
        )
        return _failure_assembly(
            spec=spec,
            prep_result=prep_res,
            registry_version=reg.registry_version,
            errors=(err,),
        )

    validation = validate_pipeline_specification(
        spec,
        dataset_profile=dataset_profile,
        task_assessment=task_assessment,
        registry=reg,
    )
    if not validation.valid:
        return _failure_assembly(
            spec=spec,
            prep_result=prep_res,
            registry_version=reg.registry_version,
            errors=validation.errors,
        )

    # 2. Verify P2 construction result validity and spec/version consistency.
    if prep_res.status != ConstructionStatus.SUCCEEDED:
        errors = prep_res.errors or (
            make_pipeline_error(
                PipelineErrorCode.ASSEMBLY_FAILED,
                "Cannot assemble pipeline from failed P2 preprocessing result",
                category=ErrorCategory.VALIDATION,
                producer="P3",
            ),
        )
        return _failure_assembly(
            spec=spec,
            prep_result=prep_res,
            registry_version=reg.registry_version,
            errors=errors,
        )

    mismatch_reasons: list[str] = []
    if prep_res.candidate_id != spec.candidate_id:
        mismatch_reasons.append("candidate_id mismatch between P1 spec and P2 result")
    if (
        prep_res.dataset_reference.dataset_id != spec.dataset_reference.dataset_id
        or prep_res.dataset_reference.dataset_version != spec.dataset_reference.dataset_version
        or prep_res.dataset_reference.fingerprint_sha256
        != spec.dataset_reference.fingerprint_sha256
    ):
        mismatch_reasons.append("dataset_reference mismatch between P1 spec and P2 result")
    if prep_res.schema_version != spec.spec_version:
        mismatch_reasons.append("schema_version mismatch between P1 spec and P2 result")
    if prep_res.registry_version != reg.registry_version:
        mismatch_reasons.append("registry_version mismatch between P2 result and active registry")
    if prep_res.spec_config_hash != spec.config_hash():
        mismatch_reasons.append("spec_config_hash mismatch between P1 spec and P2 result")
    if prep_res.preprocessing_enabled != spec.preprocessing.enabled:
        mismatch_reasons.append("preprocessing_enabled flag mismatch between P1 spec and P2 result")
    if spec.preprocessing.enabled and preprocessing.preprocessor is None:
        mismatch_reasons.append("P2 preprocessor object is missing when preprocessing is enabled")
    if not spec.preprocessing.enabled and preprocessing.preprocessor is not None:
        mismatch_reasons.append(
            "P2 preprocessor object must be None when preprocessing is disabled"
        )

    if mismatch_reasons:
        err = make_pipeline_error(
            PipelineErrorCode.CONFIG_MISMATCH,
            "; ".join(mismatch_reasons),
            category=ErrorCategory.VALIDATION,
            producer="P3",
        )
        return _failure_assembly(
            spec=spec,
            prep_result=prep_res,
            registry_version=reg.registry_version,
            errors=(err,),
        )

    # 3. Verify P2 preprocessor is unfitted and clone cleanly, or use explicit passthrough.
    passthrough_used = not spec.preprocessing.enabled
    if passthrough_used:
        prep_stage: Any = "passthrough"
    else:
        if _is_estimator_fitted(preprocessing.preprocessor):
            err = make_pipeline_error(
                PipelineErrorCode.FITTED_STATE_DETECTED,
                "P2 preprocessing object must be unfitted before P3 assembly",
                category=ErrorCategory.VALIDATION,
                producer="P3",
            )
            return _failure_assembly(
                spec=spec,
                prep_result=prep_res,
                registry_version=reg.registry_version,
                errors=(err,),
            )
        prep_stage = clone(preprocessing.preprocessor)

    # 4. Instantiate fresh estimator with validated parameters and compose sklearn Pipeline.
    try:
        estimator, applied_est_params = instantiate_estimator(
            spec.estimator,
            task_type=spec.task_type,
            random_state=spec.random_state,
            registry=reg,
        )
        pipeline = Pipeline(
            [
                ("preprocessor", prep_stage),
                ("estimator", estimator),
            ]
        )
        if _is_estimator_fitted(pipeline):
            raise PipelineError(
                make_pipeline_error(
                    PipelineErrorCode.FITTED_STATE_DETECTED,
                    "Assembled pipeline unexpectedly exhibited fitted state",
                    category=ErrorCategory.VALIDATION,
                    producer="P3",
                )
            )
    except PipelineError as exc:
        return _failure_assembly(
            spec=spec,
            prep_result=prep_res,
            registry_version=reg.registry_version,
            errors=(exc.error_info,),
        )
    except Exception as exc:
        err = make_pipeline_error(
            PipelineErrorCode.ASSEMBLY_FAILED,
            f"Pipeline composition failed: {type(exc).__name__}",
            category=ErrorCategory.EXECUTION,
            producer="P3",
        )
        return _failure_assembly(
            spec=spec,
            prep_result=prep_res,
            registry_version=reg.registry_version,
            errors=(err,),
        )

    assert prep_res.preprocessing_config_hash is not None
    full_hash = _compute_full_config_hash(
        spec=spec,
        preprocessing_hash=prep_res.preprocessing_config_hash,
        estimator_id=spec.estimator.component_id,
        estimator_params=applied_est_params,
        registry_version=reg.registry_version,
    )
    diagnostics = (
        ("Preprocessing disabled; assembled with explicit 'passthrough' stage",)
        if passthrough_used
        else ("Assembled unfitted ColumnTransformer/Pipeline preprocessor with fresh estimator",)
    )
    return AssembledPipelineArtifact(
        pipeline=pipeline,
        result=PipelineAssemblyMetadata(
            status=AssemblyStatus.SUCCEEDED,
            candidate_id=spec.candidate_id,
            run_id=spec.run_id,
            task_id=spec.task_id,
            dataset_reference=spec.dataset_reference,
            task_type=spec.task_type,
            preprocessing_enabled=spec.preprocessing.enabled,
            passthrough_used=passthrough_used,
            estimator_id=spec.estimator.component_id,
            estimator_params=applied_est_params,
            preprocessing_config_hash=prep_res.preprocessing_config_hash,
            spec_version=spec.spec_version,
            registry_version=reg.registry_version,
            dependency_versions=reg.dependency_versions(),
            full_config_hash=full_hash,
            random_state=spec.random_state,
            diagnostics=diagnostics,
        ),
        spec=spec,
        preprocessing_result=prep_res,
    )


def build_and_assemble_pipeline(
    spec: PipelineSpecification,
    *,
    dataset_profile: DatasetProfile,
    task_assessment: TaskUnderstandingAssessment,
    registry: ComponentRegistry | None = None,
) -> AssembledPipelineArtifact:
    """Execute P2 preprocessing construction followed by P3 complete pipeline assembly."""
    reg = registry if registry is not None else get_default_registry()
    prep_artifact = build_preprocessor(
        spec,
        dataset_profile=dataset_profile,
        task_assessment=task_assessment,
        registry=reg,
    )
    return assemble_model_pipeline(
        spec,
        preprocessing=prep_artifact,
        dataset_profile=dataset_profile,
        task_assessment=task_assessment,
        registry=reg,
    )
