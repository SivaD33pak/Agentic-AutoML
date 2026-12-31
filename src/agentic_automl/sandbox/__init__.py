"""Section 05 Deterministic Validation & Controlled Sandbox Execution (P4).

- P4.1 (XIV-80): Independent final-artifact validator enforcing P1-P3 structured boundary.
- P4.2 (XIV-81): Fail-closed runtime, security, and detectable ML execution-integrity policy.
- P4.3 (XIV-82): Restricted prebuilt Docker sandbox (network=none, non-root, safe mounts).
- P4.4 (XIV-83): Execution monitoring, outcome classification, cleanup, and P4->A1 signal mapping.
"""

from agentic_automl.sandbox.policy import (
    sanitize_sandbox_output,
    validate_execution_policy,
    validate_ml_integrity,
)
from agentic_automl.sandbox.runtime import (
    DockerCliSandboxAdapter,
    P4ExecutionTerminator,
    RawContainerRun,
    SandboxManager,
    SandboxRuntimeAdapter,
)
from agentic_automl.sandbox.schemas import (
    ArtifactCheckResult,
    ArtifactValidationReport,
    CleanupStatus,
    EffectiveResourceLimits,
    ExecutionOutcomeStatus,
    ObservedResourceMetrics,
    PolicyValidationReport,
    ResourceLimits,
    SandboxErrorCode,
    SandboxExecutionPolicy,
    SandboxExecutionRequest,
    SandboxExecutionResult,
    SandboxMount,
    TrainingContextReference,
    make_sandbox_error,
    map_outcome_to_a1_signal,
)
from agentic_automl.sandbox.settings import DOCKER_LIMITATIONS_NOTICE, SandboxSettings
from agentic_automl.sandbox.validator import (
    is_sklearn_object_fitted,
    validate_pipeline_artifact,
)

__all__ = [
    "DOCKER_LIMITATIONS_NOTICE",
    "ArtifactCheckResult",
    "ArtifactValidationReport",
    "CleanupStatus",
    "DockerCliSandboxAdapter",
    "EffectiveResourceLimits",
    "ExecutionOutcomeStatus",
    "ObservedResourceMetrics",
    "P4ExecutionTerminator",
    "PolicyValidationReport",
    "RawContainerRun",
    "ResourceLimits",
    "SandboxErrorCode",
    "SandboxExecutionPolicy",
    "SandboxExecutionRequest",
    "SandboxExecutionResult",
    "SandboxManager",
    "SandboxMount",
    "SandboxRuntimeAdapter",
    "SandboxSettings",
    "TrainingContextReference",
    "is_sklearn_object_fitted",
    "make_sandbox_error",
    "map_outcome_to_a1_signal",
    "sanitize_sandbox_output",
    "validate_execution_policy",
    "validate_ml_integrity",
    "validate_pipeline_artifact",
]
