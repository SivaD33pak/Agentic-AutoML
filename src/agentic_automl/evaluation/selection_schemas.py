"""M3 Typed contracts for candidate comparison, selection policy, and final-test gating."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentic_automl.contracts import (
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
from agentic_automl.evaluation.reliability_schemas import DiagnosticStatus
from agentic_automl.pipelines import PipelineSpecification, PipelineTaskType
from agentic_automl.training import (
    FinalTestAuthorizationToken,
    FinalTestEvaluationResult,
    MetricDirection,
    MetricIdentity,
    TrainingJobStatus,
)


class SelectionErrorCode(StrEnum):
    """Normalized M3 error codes mapped onto F3 ErrorInfo."""

    NO_CANDIDATES = "M3.NO_CANDIDATES"
    PROTOCOL_MISMATCH = "M3.PROTOCOL_MISMATCH"
    NO_ELIGIBLE_CANDIDATES = "M3.NO_ELIGIBLE_CANDIDATES"
    SELECTION_LOCKED = "M3.SELECTION_LOCKED"
    FINAL_TEST_FAILED = "M3.FINAL_TEST_FAILED"
    INVALID_RELIABILITY_STAGE = "M3.INVALID_RELIABILITY_STAGE"


class SelectionError(Exception):
    """Domain exception raised by M3 carrying a privacy-safe F3 ErrorInfo."""

    def __init__(self, error_info: ErrorInfo) -> None:
        super().__init__(error_info.message)
        self.error_info = error_info


def make_selection_error(
    code: SelectionErrorCode,
    message: str,
    *,
    category: ErrorCategory,
    severity: ErrorSeverity = ErrorSeverity.ERROR,
    retryable: bool = False,
    details: Mapping[str, Any] | None = None,
    cause: ErrorInfo | None = None,
) -> ErrorInfo:
    """Construct a privacy-safe F3 ErrorInfo envelope owned by M3."""
    return ErrorInfo(
        metadata=ContractMetadata(schema_name="f3.error_info", producer="M3"),
        code=code.value,
        category=category,
        severity=severity,
        message=message,
        retryable=retryable,
        details=dict(details) if details is not None else {},
        producer="M3",
        cause=cause,
    )


class EligibilityStatus(StrEnum):
    """Explicit M3.1 candidate eligibility states."""

    ELIGIBLE = "eligible"
    INELIGIBLE = "ineligible"
    INCOMPLETE = "incomplete"


class TieBreakerRule(StrEnum):
    """Explicit deterministic tie-breakers applied only on primary-metric ties."""

    LOWER_CV_STD = "lower_cv_std"
    BETTER_RELIABILITY = "better_reliability"
    LOWER_DURATION = "lower_duration"
    SIMPLER_PIPELINE = "simpler_pipeline"
    CANDIDATE_ID_ORDER = "candidate_id_order"


class ReliabilityPolicyMode(StrEnum):
    """How M3 consumes pre-selection M4 reliability evidence."""

    DISABLED = "disabled"
    ADVISORY = "advisory"
    REQUIRED_NON_FAIL = "required_non_fail"
    REQUIRED_PASS = "required_pass"


class SelectionPolicy(BaseModel):
    """Explicit, transparent primary-metric-first M3 selection policy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    policy_version: str = Field(default="m3-1.0", min_length=1, max_length=32)
    primary_metric: str = Field(min_length=1, max_length=64)
    direction: MetricDirection
    tie_epsilon: float = Field(default=1e-9, ge=0.0, le=1e-2)
    tie_breakers: tuple[TieBreakerRule, ...] = (
        TieBreakerRule.LOWER_CV_STD,
        TieBreakerRule.BETTER_RELIABILITY,
        TieBreakerRule.LOWER_DURATION,
        TieBreakerRule.SIMPLER_PIPELINE,
        TieBreakerRule.CANDIDATE_ID_ORDER,
    )
    reliability_mode: ReliabilityPolicyMode = ReliabilityPolicyMode.DISABLED
    max_duration_seconds: float | None = Field(default=None, gt=0.0)
    require_non_tie_for_selection: bool = False


class CandidateEvidenceRecord(BaseModel):
    """Normalized M1/M2/M4 evidence record consumed by M3."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: CandidateId
    experiment_id: ExperimentId
    source_kind: str = Field(pattern=r"^(m1_candidate|m1_baseline|m2_trial)$")
    is_baseline: bool = False
    estimator_id: str = Field(min_length=2, max_length=64)
    estimator_params: dict[str, Any] = Field(default_factory=dict)
    pipeline_config_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    dataset_reference: DatasetReference
    task_type: PipelineTaskType
    status: TrainingJobStatus
    metric_identity: MetricIdentity | None = None
    primary_score: float | None = None
    cv_std: float | None = Field(default=None, ge=0.0)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    pipeline_complexity_steps: int = Field(default=1, ge=1)
    reliability_status: DiagnosticStatus | None = None
    reliability_assessment_id: str | None = None
    pipeline_spec: PipelineSpecification | None = None


class EligibilityDecision(BaseModel):
    """Explains why a candidate was classified eligible, ineligible, or incomplete."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: CandidateId
    status: EligibilityStatus
    reasons: tuple[str, ...] = ()


class RankedCandidateEntry(BaseModel):
    """One ranked eligible candidate in the M3 comparison table."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rank: int = Field(ge=1)
    candidate_id: CandidateId
    estimator_id: str = Field(min_length=2, max_length=64)
    pipeline_config_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    primary_metric: str = Field(min_length=1, max_length=64)
    primary_score: float
    cv_std: float | None = None
    duration_seconds: float = Field(ge=0.0)
    reliability_status: DiagnosticStatus | None = None
    is_baseline: bool = False
    tied_with_top: bool = False


class SelectionOutcomeStatus(StrEnum):
    """Explicit M3 selection resolution outcome."""

    SELECTED = "selected"
    SELECTED_WITH_TIE_BREAKER = "selected_with_tie_breaker"
    INCONCLUSIVE = "inconclusive"
    NO_ELIGIBLE_CANDIDATES = "no_eligible_candidates"


class SelectionRecord(BaseModel):
    """F3-composed authoritative M3 selection, rationale, and final-test authorization record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="m3.selection_record", producer="M3")
    )
    selection_record_id: str = Field(min_length=3, max_length=128)
    run_id: RunId
    correlation_id: CorrelationId
    dataset_reference: DatasetReference
    policy: SelectionPolicy
    outcome_status: SelectionOutcomeStatus
    selection_locked: bool = False
    selected_candidate_id: CandidateId | None = None
    selected_experiment_id: ExperimentId | None = None
    selected_estimator_id: str | None = None
    locked_config_hash: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    tie_detected: bool = False
    tie_breaker_used: TieBreakerRule | None = None
    eligibility_decisions: tuple[EligibilityDecision, ...] = ()
    comparison_table: tuple[RankedCandidateEntry, ...] = ()
    selection_rationale: str = Field(min_length=1, max_length=2000)
    warnings: tuple[str, ...] = ()
    final_test_authorization: FinalTestAuthorizationToken | None = None
    final_test_completed: bool = False
    final_test_result: FinalTestEvaluationResult | None = None
    events: tuple[RunEvent, ...] = ()
    created_at: UtcDatetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _validate_selection_invariants(self) -> SelectionRecord:
        if self.metadata.schema_name != "m3.selection_record":
            raise ValueError(
                "SelectionRecord metadata.schema_name must be 'm3.selection_record'"
            )
        if self.outcome_status in {
            SelectionOutcomeStatus.SELECTED,
            SelectionOutcomeStatus.SELECTED_WITH_TIE_BREAKER,
        }:
            if (
                not self.selection_locked
                or self.selected_candidate_id is None
                or self.locked_config_hash is None
                or self.final_test_authorization is None
            ):
                raise ValueError(
                    "Selected outcome requires locked candidate, config hash, and M3 authorization"
                )
        elif self.final_test_authorization is not None:
            raise ValueError(
                "Non-selected outcome must not issue FinalTestAuthorizationToken"
            )
        return self
