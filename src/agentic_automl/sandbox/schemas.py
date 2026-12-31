"""P4 Typed validation, policy, execution result, and A1 signal mapping contracts."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agentic_automl.contracts import (
    ArtifactReference,
    CandidateId,
    ContractMetadata,
    CorrelationId,
    ErrorCategory,
    ErrorInfo,
    ErrorSeverity,
    RequestId,
    RunId,
    TaskId,
    UtcDatetime,
    utc_now,
)
from agentic_automl.data import DatasetProfile, TaskUnderstandingAssessment
from agentic_automl.pipelines import PipelineSpecification, PipelineTaskType
from agentic_automl.sandbox.settings import DOCKER_LIMITATIONS_NOTICE


class SandboxErrorCode(StrEnum):
    """Normalized P4 error codes mapped onto F3 ErrorInfo."""

    INVALID_INPUT_TYPE = "P4.INVALID_INPUT_TYPE"
    VALIDATION_FAILED = "P4.VALIDATION_FAILED"
    FITTED_PIPELINE_REJECTED = "P4.FITTED_PIPELINE_REJECTED"
    UNSUPPORTED_STRUCTURE = "P4.UNSUPPORTED_STRUCTURE"
    POLICY_REJECTED = "P4.POLICY_REJECTED"
    ML_INTEGRITY_FAILED = "P4.ML_INTEGRITY_FAILED"
    IMAGE_UNAVAILABLE = "P4.IMAGE_UNAVAILABLE"
    SANDBOX_INFRASTRUCTURE_FAILED = "P4.SANDBOX_INFRASTRUCTURE_FAILED"
    CANDIDATE_RUNTIME_FAILED = "P4.CANDIDATE_RUNTIME_FAILED"
    TIMEOUT = "P4.TIMEOUT"
    RESOURCE_LIMIT_TERMINATED = "P4.RESOURCE_LIMIT_TERMINATED"
    CANCELLED = "P4.CANCELLED"
    CLEANUP_FAILED = "P4.CLEANUP_FAILED"


class ExecutionOutcomeStatus(StrEnum):
    """Distinguishable terminal outcomes emitted by P4 (P4.5)."""

    SUCCEEDED = "succeeded"
    VALIDATION_REJECTED = "validation_rejected"
    POLICY_REJECTED = "policy_rejected"
    CANDIDATE_FAILED = "candidate_failed"
    INFRASTRUCTURE_FAILED = "infrastructure_failed"
    TIMED_OUT = "timed_out"
    RESOURCE_LIMIT_TERMINATED = "resource_limit_terminated"
    CANCELLED = "cancelled"
    CLEANUP_FAILED = "cleanup_failed"


class CleanupStatus(StrEnum):
    """Cleanup outcome reported after every sandbox lifecycle."""

    NOT_NEEDED = "not_needed"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


def make_sandbox_error(
    code: SandboxErrorCode,
    message: str,
    *,
    category: ErrorCategory,
    severity: ErrorSeverity = ErrorSeverity.ERROR,
    retryable: bool = False,
    details: Mapping[str, Any] | None = None,
    cause: ErrorInfo | None = None,
) -> ErrorInfo:
    """Construct a privacy-safe F3 ErrorInfo envelope owned by P4."""
    return ErrorInfo(
        metadata=ContractMetadata(schema_name="f3.error_info", producer="P4"),
        code=code.value,
        category=category,
        severity=severity,
        message=message,
        retryable=retryable,
        details=dict(details) if details is not None else {},
        producer="P4",
        cause=cause,
    )


class ResourceLimits(BaseModel):
    """Requested sandbox resource bounds supplied via A1/F1 configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cpu_limit: float = Field(default=1.0, gt=0.0, le=64.0)
    memory_mb: int = Field(default=1024, ge=64, le=131_072)
    disk_mb: int = Field(default=256, ge=16, le=65_536)
    pids_limit: int = Field(default=64, ge=8, le=4096)
    timeout_seconds: float = Field(default=120.0, gt=0.0, le=3600.0)


class EffectiveResourceLimits(BaseModel):
    """Actual sandbox limits verified/applied by the container runtime (P4 Section 16.5)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cpu_limit: float = Field(gt=0.0)
    memory_mb: int = Field(ge=1)
    disk_mb: int = Field(ge=1)
    pids_limit: int = Field(ge=1)
    timeout_seconds: float = Field(gt=0.0)
    network_disabled: bool
    user: str = Field(min_length=1, max_length=64)
    read_only_root_fs: bool
    capabilities_dropped: bool
    no_new_privileges: bool
    verified_by_runtime: bool = False


class ObservedResourceMetrics(BaseModel):
    """Observed execution timing and resource signals captured from the sandbox."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    duration_seconds: float = Field(ge=0.0)
    exit_code: int | None = None
    oom_killed: bool = False
    peak_memory_mb: float | None = Field(default=None, ge=0.0)
    cpu_usage_seconds: float | None = Field(default=None, ge=0.0)


class SandboxMount(BaseModel):
    """Explicit least-privilege workspace-relative mount request."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    host_relative_path: str = Field(min_length=1, max_length=256)
    container_path: str = Field(min_length=2, max_length=256)
    read_only: bool = True


class TrainingContextReference(BaseModel):
    """M1/A1 training execution metadata checked by P4 ML integrity rules (P4.3)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_column: str = Field(min_length=1, max_length=256)
    task_type: PipelineTaskType
    evaluation_metric: str = Field(min_length=1, max_length=64)
    cv_folds: int = Field(default=5, ge=2, le=20)
    fit_preprocessing_inside_folds: bool = True
    use_validation_or_test_for_fit: bool = False
    dataset_lease_id: str | None = Field(default=None, max_length=128)


class SandboxExecutionPolicy(BaseModel):
    """Requested runtime & security policy validated fail-closed before execution (P4.2)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    image: str = Field(min_length=3, max_length=256)
    worker_mode: str = Field(default="verify_p3_assembly", min_length=1, max_length=64)
    network_disabled: bool = True
    allow_dynamic_installs: bool = False
    allow_host_credentials: bool = False
    allow_docker_socket: bool = False
    non_root_user: str = Field(default="10001:10001", min_length=1, max_length=64)
    read_only_root_fs: bool = True
    drop_all_capabilities: bool = True
    no_new_privileges: bool = True
    mounts: tuple[SandboxMount, ...] = ()
    env_vars: dict[str, str] = Field(default_factory=dict)
    limits: ResourceLimits = Field(default_factory=ResourceLimits)


class ArtifactCheckResult(BaseModel):
    """Individual deterministic validation check outcome."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    check_name: str = Field(min_length=1, max_length=64)
    passed: bool
    severity: str = Field(default="info", pattern=r"^(info|warning|error)$")
    message: str = Field(min_length=1, max_length=512)


class ArtifactValidationReport(BaseModel):
    """P4.1 independent final-artifact validation report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    valid: bool
    checks: tuple[ArtifactCheckResult, ...] = ()
    failure_reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    full_config_hash: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    registry_version: str | None = Field(default=None, max_length=32)
    schema_version: str | None = Field(default=None, max_length=32)


class PolicyValidationReport(BaseModel):
    """P4.2 security and execution policy validation report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    allowed: bool
    checks: tuple[ArtifactCheckResult, ...] = ()
    failure_reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


class SandboxExecutionRequest(BaseModel):
    """Structured Option A execution request handed to P4 SandboxManager."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: RunId
    candidate_id: CandidateId
    correlation_id: CorrelationId
    request_id: RequestId | None = None
    task_id: TaskId | None = None
    spec: PipelineSpecification
    dataset_profile: DatasetProfile
    task_assessment: TaskUnderstandingAssessment
    dataset_relative_path: str | None = Field(default=None, max_length=256)
    job_config: dict[str, Any] | None = None
    training_context: TrainingContextReference
    policy: SandboxExecutionPolicy


class SandboxExecutionResult(BaseModel):
    """F3-composed typed execution result returned by P4 to A1/M1 (P4.5)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(
            schema_name="p4.sandbox_execution_result",
            producer="P4",
        )
    )
    run_id: RunId
    candidate_id: CandidateId
    correlation_id: CorrelationId
    status: ExecutionOutcomeStatus
    validation_report: ArtifactValidationReport | None = None
    policy_report: PolicyValidationReport | None = None
    ml_integrity_checks: tuple[ArtifactCheckResult, ...] = ()
    effective_limits: EffectiveResourceLimits | None = None
    observed_metrics: ObservedResourceMetrics | None = None
    termination_reason: str | None = Field(default=None, max_length=256)
    cleanup_status: CleanupStatus = CleanupStatus.NOT_NEEDED
    cleanup_error: str | None = Field(default=None, max_length=512)
    lease_release_ready: bool = False
    stdout: str = ""
    stderr: str = ""
    output_truncated: bool = False
    worker_output: dict[str, Any] = Field(default_factory=dict)
    artifact_references: tuple[ArtifactReference, ...] = ()
    provenance: dict[str, Any] = Field(default_factory=dict)
    docker_limitations_notice: str = DOCKER_LIMITATIONS_NOTICE
    started_at: UtcDatetime = Field(default_factory=utc_now)
    finished_at: UtcDatetime = Field(default_factory=utc_now)
    error: ErrorInfo | None = None


def map_outcome_to_a1_signal(result: SandboxExecutionResult) -> dict[str, Any]:
    """Explicit P4->A1 lifecycle signal mapping (A1 retains sole transition authority)."""
    disposition_map = {
        ExecutionOutcomeStatus.SUCCEEDED: "completed",
        ExecutionOutcomeStatus.VALIDATION_REJECTED: "rejected",
        ExecutionOutcomeStatus.POLICY_REJECTED: "rejected",
        ExecutionOutcomeStatus.CANDIDATE_FAILED: "candidate_failed",
        ExecutionOutcomeStatus.INFRASTRUCTURE_FAILED: "retryable_infra_failure",
        ExecutionOutcomeStatus.TIMED_OUT: "timed_out",
        ExecutionOutcomeStatus.RESOURCE_LIMIT_TERMINATED: "resource_exhausted",
        ExecutionOutcomeStatus.CANCELLED: "cancelled",
        ExecutionOutcomeStatus.CLEANUP_FAILED: "cleanup_alert",
    }
    return {
        "run_id": result.run_id,
        "candidate_id": result.candidate_id,
        "outcome": result.status.value,
        "a1_suggested_disposition": disposition_map[result.status],
        "retryable_infrastructure": result.status
        == ExecutionOutcomeStatus.INFRASTRUCTURE_FAILED,
        "candidate_fault": result.status
        in {
            ExecutionOutcomeStatus.VALIDATION_REJECTED,
            ExecutionOutcomeStatus.CANDIDATE_FAILED,
            ExecutionOutcomeStatus.TIMED_OUT,
            ExecutionOutcomeStatus.RESOURCE_LIMIT_TERMINATED,
        },
        "cleanup_completed": result.cleanup_status != CleanupStatus.FAILED,
        "lease_release_ready": result.lease_release_ready,
    }
