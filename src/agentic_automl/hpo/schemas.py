"""M2 Typed contracts for search spaces, Optuna study configuration, and trial outcomes."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentic_automl.contracts import (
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
from agentic_automl.pipelines import ParameterSearchSpace, PipelineSpecification
from agentic_automl.training import (
    EvaluationScope,
    MetricDirection,
    SplitConfig,
    TrainingResult,
)


class HPOErrorCode(StrEnum):
    """Normalized M2 error codes mapped onto F3 ErrorInfo."""

    INVALID_SEARCH_SPACE = "M2.INVALID_SEARCH_SPACE"
    INVALID_TRIAL_CONFIG = "M2.INVALID_TRIAL_CONFIG"
    BUDGET_EXCEEDED = "M2.BUDGET_EXCEEDED"
    STUDY_FAILED = "M2.STUDY_FAILED"
    FINAL_TEST_FORBIDDEN = "M2.FINAL_TEST_FORBIDDEN"


class HPOError(Exception):
    """Domain exception raised by M2 carrying a privacy-safe F3 ErrorInfo."""

    def __init__(self, error_info: ErrorInfo) -> None:
        super().__init__(error_info.message)
        self.error_info = error_info


def make_hpo_error(
    code: HPOErrorCode,
    message: str,
    *,
    category: ErrorCategory,
    severity: ErrorSeverity = ErrorSeverity.ERROR,
    retryable: bool = False,
    details: Mapping[str, Any] | None = None,
    cause: ErrorInfo | None = None,
) -> ErrorInfo:
    """Construct a privacy-safe F3 ErrorInfo envelope owned by M2."""
    return ErrorInfo(
        metadata=ContractMetadata(schema_name="f3.error_info", producer="M2"),
        code=code.value,
        category=category,
        severity=severity,
        message=message,
        retryable=retryable,
        details=dict(details) if details is not None else {},
        producer="M2",
        cause=cause,
    )


class SamplerKind(StrEnum):
    """Supported MVP Optuna samplers."""

    TPE = "tpe"
    RANDOM = "random"


class PrunerKind(StrEnum):
    """Supported optional Optuna pruners."""

    NONE = "none"
    MEDIAN = "median"


class TrialOutcomeStatus(StrEnum):
    """Distinguishable M2 trial outcomes separating poor performance from errors."""

    COMPLETED = "completed"
    COMPLETED_POOR_PERFORMANCE = "completed_poor_performance"
    FAILED = "failed"
    PRUNED = "pruned"
    TIMED_OUT = "timed_out"
    INVALID_CONFIG = "invalid_config"
    RESOURCE_EXHAUSTED = "resource_exhausted"
    CANCELLED = "cancelled"


class SearchDimensionSpec(BaseModel):
    """One registry-derived tunable hyperparameter dimension."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    optuna_name: str = Field(min_length=1, max_length=128)
    target_role: str = Field(pattern=r"^(estimator|feature_selection)$")
    component_id: str = Field(min_length=2, max_length=64)
    param_name: str = Field(min_length=1, max_length=64)
    space: ParameterSearchSpace


class CandidateSearchSpace(BaseModel):
    """Validated search space derived strictly from P1 component registry metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    base_candidate_id: CandidateId
    estimator_id: str = Field(min_length=2, max_length=64)
    feature_selector_id: str | None = Field(default=None, max_length=64)
    registry_version: str = Field(min_length=1, max_length=32)
    dimensions: tuple[SearchDimensionSpec, ...] = ()


class HPOBudget(BaseModel):
    """Bounded trial and wall-clock execution limits consumed by M2."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_trials: int = Field(default=15, ge=1, le=200)
    total_timeout_seconds: float = Field(default=300.0, gt=0.0, le=7200.0)
    per_trial_timeout_seconds: float = Field(default=60.0, gt=0.0, le=1800.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> HPOBudget:
        if self.per_trial_timeout_seconds > self.total_timeout_seconds:
            raise ValueError(
                "per_trial_timeout_seconds must not exceed total_timeout_seconds"
            )
        return self


class HPOStudyConfig(BaseModel):
    """Authoritative M2 study configuration preserving metric, direction, and split."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    study_name: str = Field(min_length=1, max_length=128)
    run_id: RunId
    experiment_id: ExperimentId
    correlation_id: CorrelationId
    base_spec: PipelineSpecification
    dataset_reference: DatasetReference
    primary_metric: str = Field(min_length=1, max_length=64)
    direction: MetricDirection
    evaluation_scope: EvaluationScope = EvaluationScope.DEVELOPMENT_VALIDATION
    split_config: SplitConfig = Field(default_factory=SplitConfig)
    sampler: SamplerKind = SamplerKind.TPE
    pruner: PrunerKind = PrunerKind.NONE
    budget: HPOBudget = Field(default_factory=HPOBudget)
    budget_reference: BudgetReference | None = None
    random_seed: int = Field(default=42, ge=0, le=2**31 - 1)
    baseline_reference_score: float | None = None

    @model_validator(mode="after")
    def _enforce_no_final_test(self) -> HPOStudyConfig:
        if self.evaluation_scope != EvaluationScope.DEVELOPMENT_VALIDATION:
            raise ValueError("M2 HPO studies must strictly use DEVELOPMENT_VALIDATION scope")
        return self


class HPOTrialRecord(BaseModel):
    """Traceable record for a single sequential Optuna trial."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trial_number: int = Field(ge=0)
    trial_candidate_id: CandidateId
    config_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    params: dict[str, Any] = Field(default_factory=dict)
    status: TrialOutcomeStatus
    objective_value: float | None = None
    duration_seconds: float = Field(default=0.0, ge=0.0)
    pruned_at_step: int | None = None
    training_result: TrainingResult | None = None
    error: ErrorInfo | None = None
    created_at: UtcDatetime = Field(default_factory=utc_now)


class M2A4FeedbackSignal(BaseModel):
    """Correctable failure feedback returned from M2 to A4 without escalating budgets."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: RunId
    base_candidate_id: CandidateId
    study_name: str
    correctable: bool
    recommended_action: str = Field(min_length=1, max_length=256)
    failed_trial_count: int = Field(ge=0)
    invalid_trial_count: int = Field(ge=0)
    summary: str = Field(min_length=1, max_length=512)


class HPOSummaryResult(BaseModel):
    """Complete M2 optimization summary consumed by M3, M5, A4, and E1."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="m2.hpo_summary", producer="M2")
    )
    study_name: str = Field(min_length=1, max_length=128)
    run_id: RunId
    experiment_id: ExperimentId
    base_candidate_id: CandidateId
    correlation_id: CorrelationId
    dataset_reference: DatasetReference
    estimator_id: str = Field(min_length=2, max_length=64)
    primary_metric: str = Field(min_length=1, max_length=64)
    direction: MetricDirection
    sampler: SamplerKind
    pruner_requested: PrunerKind
    pruning_applied: bool = False
    random_seed: int = Field(ge=0, le=2**31 - 1)
    search_space: CandidateSearchSpace
    total_trials_run: int = Field(ge=0)
    completed_count: int = Field(default=0, ge=0)
    poor_performance_count: int = Field(default=0, ge=0)
    failed_count: int = Field(default=0, ge=0)
    pruned_count: int = Field(default=0, ge=0)
    timed_out_count: int = Field(default=0, ge=0)
    invalid_config_count: int = Field(default=0, ge=0)
    resource_exhausted_count: int = Field(default=0, ge=0)
    cancelled_count: int = Field(default=0, ge=0)
    best_trial_number: int | None = None
    best_candidate_id: CandidateId | None = None
    best_objective_value: float | None = None
    best_params: dict[str, Any] = Field(default_factory=dict)
    best_pipeline_spec: PipelineSpecification | None = None
    best_training_result: TrainingResult | None = None
    trials: tuple[HPOTrialRecord, ...] = ()
    duration_seconds: float = Field(default=0.0, ge=0.0)
    budget_requested: HPOBudget
    budget_exhausted_reason: str | None = None
    events: tuple[RunEvent, ...] = ()
    a4_feedback: M2A4FeedbackSignal | None = None
    created_at: UtcDatetime = Field(default_factory=utc_now)
