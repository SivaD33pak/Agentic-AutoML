"""M1 Typed contracts for training jobs, splits, metrics, diagnostics, and provenance."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentic_automl.contracts import (
    ArtifactReference,
    BudgetReference,
    CandidateId,
    ContractMetadata,
    CorrelationId,
    DatasetReference,
    ErrorCategory,
    ErrorInfo,
    ErrorSeverity,
    ExperimentId,
    RunEvent,
    RunId,
    UtcDatetime,
    utc_now,
)
from agentic_automl.pipelines import PipelineSpecification, PipelineTaskType
from agentic_automl.sandbox import SandboxExecutionResult


class TrainingErrorCode(StrEnum):
    """Normalized M1 error codes mapped onto F3 ErrorInfo."""

    INVALID_CONFIG = "M1.INVALID_CONFIG"
    INCOMPATIBLE_INPUT = "M1.INCOMPATIBLE_INPUT"
    SPLIT_FAILED = "M1.SPLIT_FAILED"
    FIT_FAILED = "M1.FIT_FAILED"
    METRIC_FAILED = "M1.METRIC_FAILED"
    INVALID_PREDICTIONS = "M1.INVALID_PREDICTIONS"
    TIMEOUT = "M1.TIMEOUT"
    RESOURCE_EXHAUSTED = "M1.RESOURCE_EXHAUSTED"
    CANCELLED = "M1.CANCELLED"
    FINAL_TEST_UNAUTHORIZED = "M1.FINAL_TEST_UNAUTHORIZED"
    SANDBOX_FAILED = "M1.SANDBOX_FAILED"


class TrainingError(Exception):
    """Domain exception raised by M1 carrying a privacy-safe F3 ErrorInfo."""

    def __init__(self, error_info: ErrorInfo) -> None:
        super().__init__(error_info.message)
        self.error_info = error_info


def make_training_error(
    code: TrainingErrorCode,
    message: str,
    *,
    category: ErrorCategory,
    severity: ErrorSeverity = ErrorSeverity.ERROR,
    retryable: bool = False,
    details: Mapping[str, Any] | None = None,
    cause: ErrorInfo | None = None,
) -> ErrorInfo:
    """Construct a privacy-safe F3 ErrorInfo envelope owned by M1."""
    return ErrorInfo(
        metadata=ContractMetadata(schema_name="f3.error_info", producer="M1"),
        code=code.value,
        category=category,
        severity=severity,
        message=message,
        retryable=retryable,
        details=dict(details) if details is not None else {},
        producer="M1",
        cause=cause,
    )


class EvaluationScope(StrEnum):
    """Distinguishes iterative development/validation from M3-authorized final test."""

    DEVELOPMENT_VALIDATION = "development_validation"
    FINAL_TEST = "final_test"


class PartitionLabel(StrEnum):
    """Explicit dataset partition label preserved across M1, M3, M4, and M5."""

    TRAIN = "train"
    VALIDATION = "validation"
    FINAL_TEST = "final_test"


class SplitStrategyKind(StrEnum):
    """Supported MVP deterministic split strategies."""

    HOLDOUT = "holdout"
    STRATIFIED_HOLDOUT = "stratified_holdout"
    KFOLD = "kfold"
    STRATIFIED_KFOLD = "stratified_kfold"


class MetricDirection(StrEnum):
    """Optimization direction for primary and secondary metrics."""

    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


class TrainingJobStatus(StrEnum):
    """Distinguishable M1 outcomes separating poor predictive score from execution failures."""

    SUCCEEDED = "succeeded"
    SUCCEEDED_POOR_PERFORMANCE = "succeeded_poor_performance"
    INVALID_CONFIG = "invalid_config"
    INCOMPATIBLE_INPUT = "incompatible_input"
    FIT_FAILED = "fit_failed"
    METRIC_FAILED = "metric_failed"
    TIMEOUT = "timeout"
    RESOURCE_EXHAUSTED = "resource_exhausted"
    CANCELLED = "cancelled"
    FINAL_TEST_UNAUTHORIZED = "final_test_unauthorized"


class SplitConfig(BaseModel):
    """Optional caller-supplied split overrides validated by M1.1 SplitManager."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    strategy: SplitStrategyKind | None = None
    test_size: float | None = Field(default=None, gt=0.05, le=0.5)
    val_size: float | None = Field(default=None, gt=0.05, le=0.5)
    n_splits: int | None = Field(default=None, ge=2, le=20)
    stratify: bool | None = None
    random_seed: int | None = Field(default=None, ge=0, le=2**31 - 1)


class SplitManifest(BaseModel):
    """Deterministic split identity and provenance without exposing raw row values."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    split_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    strategy: SplitStrategyKind
    n_splits: int = Field(ge=1, le=20)
    random_seed: int = Field(ge=0, le=2**31 - 1)
    total_rows: int = Field(ge=4)
    dev_rows: int = Field(ge=2)
    final_test_rows: int = Field(ge=1)
    stratified: bool
    dev_indices_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    test_indices_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    selection_rationale: str = Field(min_length=1, max_length=512)
    warnings: tuple[str, ...] = ()


class MetricIdentity(BaseModel):
    """Complete metric configuration identity preserved for M3 comparison & M5 reporting."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metric_name: str = Field(min_length=1, max_length=64)
    direction: MetricDirection
    averaging: str = Field(default="none", min_length=1, max_length=32)
    multiclass_mode: str = Field(default="none", min_length=1, max_length=32)
    task_type: PipelineTaskType
    validation_protocol: SplitStrategyKind
    split_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    dataset_version: str = Field(min_length=1, max_length=64)
    pipeline_config_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    partition_label: PartitionLabel


class MetricScoreSet(BaseModel):
    """Computed metrics for one partition or fold aggregate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    primary_metric_name: str = Field(min_length=1, max_length=64)
    primary_score: float | None = None
    metrics: dict[str, float | None] = Field(default_factory=dict)
    unavailable_metrics: dict[str, str] = Field(default_factory=dict)


class FoldResult(BaseModel):
    """Training and validation metrics captured on one CV fold or holdout split."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fold_index: int = Field(ge=0)
    train_rows: int = Field(ge=1)
    val_rows: int = Field(ge=1)
    train_metrics: MetricScoreSet
    val_metrics: MetricScoreSet
    duration_seconds: float = Field(ge=0.0)
    warnings: tuple[str, ...] = ()


class TrainingDiagnostics(BaseModel):
    """Structured train-vs-validation behaviour, warnings, and poor-performance flags."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    train_primary_mean: float | None = None
    val_primary_mean: float | None = None
    val_primary_std: float | None = Field(default=None, ge=0.0)
    overfit_gap: float | None = None
    overfit_warning: bool = False
    convergence_warnings: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    invalid_prediction_detected: bool = False
    duration_seconds: float = Field(default=0.0, ge=0.0)
    poor_performance: bool = False
    poor_performance_reason: str | None = Field(default=None, max_length=512)


def compute_authorization_signature(
    *,
    authorization_id: str,
    run_id: str,
    selection_record_id: str,
    candidate_id: str,
    dataset_id: str,
    dataset_version: str,
    dataset_fingerprint_sha256: str,
    pipeline_config_hash: str,
    split_id: str,
    issued_by: str,
) -> str:
    """Compute canonical SHA-256 signature binding an M3 FinalTestAuthorization to exact targets."""
    payload = {
        "authorization_id": authorization_id,
        "run_id": run_id,
        "selection_record_id": selection_record_id,
        "candidate_id": candidate_id,
        "dataset_id": dataset_id,
        "dataset_version": dataset_version,
        "dataset_fingerprint_sha256": dataset_fingerprint_sha256,
        "pipeline_config_hash": pipeline_config_hash,
        "split_id": split_id,
        "issued_by": issued_by,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


class FinalTestAuthorizationToken(BaseModel):
    """M3-issued authorization token required by M1 to evaluate untouched final test data."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    authorization_id: str = Field(min_length=3, max_length=128)
    run_id: RunId
    selection_record_id: str = Field(min_length=3, max_length=128)
    candidate_id: CandidateId
    dataset_id: str = Field(min_length=1, max_length=128)
    dataset_version: str = Field(min_length=1, max_length=64)
    dataset_fingerprint_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    pipeline_config_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    split_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    issued_by: str = Field(default="M3", pattern=r"^M3$")
    issued_at: UtcDatetime = Field(default_factory=utc_now)
    signature_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


def verify_final_test_authorization(
    token: FinalTestAuthorizationToken | None,
    *,
    run_id: str,
    candidate_id: str,
    dataset_reference: DatasetReference,
    pipeline_config_hash: str,
    split_id: str,
) -> tuple[bool, str | None]:
    """Deterministically verify that an M3 FinalTestAuthorizationToken matches exact context."""
    if token is None:
        return False, "Final-test evaluation requires explicit M3 FinalTestAuthorizationToken"
    if token.issued_by != "M3":
        return False, f"Authorization must be issued by M3, got '{token.issued_by}'"
    if token.run_id != run_id:
        return False, "Authorization run_id mismatch"
    if token.candidate_id != candidate_id:
        return False, "Authorization candidate_id mismatch"
    if (
        token.dataset_id != dataset_reference.dataset_id
        or token.dataset_version != dataset_reference.dataset_version
        or token.dataset_fingerprint_sha256 != dataset_reference.fingerprint_sha256
    ):
        return False, "Authorization dataset identity/version/fingerprint mismatch"
    if token.pipeline_config_hash != pipeline_config_hash:
        return False, "Authorization pipeline_config_hash mismatch"
    if token.split_id != split_id:
        return False, "Authorization split_id mismatch"

    expected_sig = compute_authorization_signature(
        authorization_id=token.authorization_id,
        run_id=token.run_id,
        selection_record_id=token.selection_record_id,
        candidate_id=token.candidate_id,
        dataset_id=token.dataset_id,
        dataset_version=token.dataset_version,
        dataset_fingerprint_sha256=token.dataset_fingerprint_sha256,
        pipeline_config_hash=token.pipeline_config_hash,
        split_id=token.split_id,
        issued_by=token.issued_by,
    )
    if token.signature_sha256 != expected_sig:
        return False, "Authorization signature verification failed"
    return True, None


class TrainingJobRequest(BaseModel):
    """M1-owned request specifying one authorized candidate or HPO-trial training job."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: RunId
    experiment_id: ExperimentId
    candidate_id: CandidateId
    correlation_id: CorrelationId
    trial_id: int | None = Field(default=None, ge=0)
    spec: PipelineSpecification
    dataset_reference: DatasetReference
    target_column: str = Field(min_length=1, max_length=256)
    task_type: PipelineTaskType
    primary_metric: str | None = Field(default=None, max_length=64)
    evaluation_scope: EvaluationScope = EvaluationScope.DEVELOPMENT_VALIDATION
    split_config: SplitConfig = Field(default_factory=SplitConfig)
    random_seed: int = Field(default=42, ge=0, le=2**31 - 1)
    budget_reference: BudgetReference | None = None
    final_test_authorization: FinalTestAuthorizationToken | None = None
    is_baseline: bool = False
    baseline_reference_score: float | None = None
    dataset_delimiter: str = Field(default=",", min_length=1, max_length=1)
    dataset_encoding: str = Field(default="utf-8", min_length=1, max_length=64)
    dataset_has_header: bool = True
    persist_finalized_pipeline: bool = False

    @model_validator(mode="after")
    def _validate_job_invariants(self) -> TrainingJobRequest:
        if self.target_column != self.spec.target_column:
            raise ValueError("TrainingJobRequest.target_column must match spec.target_column")
        if self.task_type != self.spec.task_type:
            raise ValueError("TrainingJobRequest.task_type must match spec.task_type")
        if (
            self.dataset_reference.dataset_id != self.spec.dataset_reference.dataset_id
            or self.dataset_reference.dataset_version != self.spec.dataset_reference.dataset_version
            or self.dataset_reference.fingerprint_sha256
            != self.spec.dataset_reference.fingerprint_sha256
        ):
            raise ValueError(
                "TrainingJobRequest.dataset_reference must match spec.dataset_reference"
            )
        if self.evaluation_scope == EvaluationScope.FINAL_TEST and (
            self.final_test_authorization is None
        ):
            raise ValueError(
                "FINAL_TEST evaluation_scope requires explicit M3 final_test_authorization"
            )
        return self


class TrainingResult(BaseModel):
    """F3-composed M1 development/validation training outcome and provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="m1.training_result", producer="M1")
    )
    run_id: RunId
    experiment_id: ExperimentId
    candidate_id: CandidateId
    trial_id: int | None = None
    correlation_id: CorrelationId
    is_baseline: bool = False
    status: TrainingJobStatus
    dataset_reference: DatasetReference
    target_column: str = Field(min_length=1, max_length=256)
    task_type: PipelineTaskType
    pipeline_spec_version: str = Field(min_length=1, max_length=32)
    registry_version: str = Field(min_length=1, max_length=32)
    pipeline_config_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    estimator_id: str = Field(min_length=2, max_length=64)
    estimator_params: dict[str, Any] = Field(default_factory=dict)
    split_manifest: SplitManifest | None = None
    metric_identity: MetricIdentity | None = None
    train_metrics: MetricScoreSet | None = None
    validation_metrics: MetricScoreSet | None = None
    fold_results: tuple[FoldResult, ...] = ()
    diagnostics: TrainingDiagnostics = Field(default_factory=TrainingDiagnostics)
    environment_versions: dict[str, str] = Field(default_factory=dict)
    random_seed: int = Field(ge=0, le=2**31 - 1)
    same_pipeline_object_verified: bool = False
    duration_seconds: float = Field(ge=0.0)
    artifact_references: tuple[ArtifactReference, ...] = ()
    error: ErrorInfo | None = None
    created_at: UtcDatetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _validate_result_invariants(self) -> TrainingResult:
        if self.metadata.schema_name != "m1.training_result":
            raise ValueError("TrainingResult metadata.schema_name must be 'm1.training_result'")
        if self.status in {
            TrainingJobStatus.SUCCEEDED,
            TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE,
        }:
            if self.metric_identity is None or self.validation_metrics is None:
                raise ValueError(
                    "Succeeded TrainingResult must include metric_identity and validation_metrics"
                )
            if self.metric_identity.partition_label != PartitionLabel.VALIDATION:
                raise ValueError(
                    "Development TrainingResult metric_identity.partition_label must be VALIDATION"
                )
        elif self.error is None:
            raise ValueError("Non-succeeded TrainingResult must carry structured ErrorInfo")
        return self


class FinalTestEvaluationResult(BaseModel):
    """M3-authorized evaluation result on the untouched final test partition."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="m1.final_test_result", producer="M1")
    )
    run_id: RunId
    experiment_id: ExperimentId
    candidate_id: CandidateId
    selection_record_id: str = Field(min_length=3, max_length=128)
    authorization_id: str = Field(min_length=3, max_length=128)
    dataset_reference: DatasetReference
    pipeline_config_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    split_manifest: SplitManifest | None = None
    metric_identity: MetricIdentity | None = None
    test_metrics: MetricScoreSet | None = None
    test_rows: int = Field(default=0, ge=0)
    train_dev_rows: int = Field(default=0, ge=0)
    status: TrainingJobStatus
    duration_seconds: float = Field(default=0.0, ge=0.0)
    same_pipeline_object_verified: bool = False
    environment_versions: dict[str, str] = Field(default_factory=dict)
    finalized_pipeline_relpath: str | None = None
    finalized_pipeline_sha256: str | None = None
    error: ErrorInfo | None = None
    created_at: UtcDatetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _validate_final_test_invariants(self) -> FinalTestEvaluationResult:
        if self.metadata.schema_name != "m1.final_test_result":
            raise ValueError(
                "FinalTestEvaluationResult metadata.schema_name must be 'm1.final_test_result'"
            )
        if self.status in {
            TrainingJobStatus.SUCCEEDED,
            TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE,
        }:
            if self.metric_identity is None or self.test_metrics is None:
                raise ValueError(
                    "Succeeded FinalTestEvaluationResult requires metric_identity and test_metrics"
                )
            if self.metric_identity.partition_label != PartitionLabel.FINAL_TEST:
                raise ValueError(
                    "FinalTestEvaluationResult metric_identity.partition_label must be FINAL_TEST"
                )
        elif self.error is None:
            raise ValueError("Failed FinalTestEvaluationResult must carry structured ErrorInfo")
        return self


class M1A4FeedbackSignal(BaseModel):
    """Structured failure/poor-score feedback emitted by M1 for bounded A4 replanning."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: RunId
    candidate_id: CandidateId
    trial_id: int | None = None
    status: TrainingJobStatus
    correctable: bool
    recommended_action: str = Field(min_length=1, max_length=256)
    error_code: str | None = None
    summary: str = Field(min_length=1, max_length=512)


class CandidateExecutionEnvelope(BaseModel):
    """Separates M1 training semantics from P4 sandbox execution/cleanup results (Sec 14.3)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    training_result: TrainingResult | None = None
    final_test_result: FinalTestEvaluationResult | None = None
    sandbox_result: SandboxExecutionResult
    events: tuple[RunEvent, ...] = ()
    a4_feedback: M1A4FeedbackSignal | None = None
