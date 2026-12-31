"""A3 — Typed schemas for adaptive candidate budgeting, diversity, priority & allocation."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentic_automl.agents.plan_schemas import ExperimentPlan
from agentic_automl.contracts import (
    CandidateId,
    ContractMetadata,
    CorrelationId,
    DatasetReference,
    PlanId,
    RunId,
    UtcDatetime,
    utc_now,
)


class AllocationStrategyKind(StrEnum):
    """Approved A3 candidate resource allocation policy."""

    EQUAL_THEN_ADJUST = "equal_then_adjust"


class AllowanceProposal(BaseModel):
    """Option A pre-generation allowance proposed by A3 for A1 authorization."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    policy_version: str = Field(min_length=1, max_length=32)
    proposed_allowance: int = Field(ge=0, le=20)
    min_bound: int = Field(ge=0)
    max_bound: int = Field(ge=0)
    can_proceed: bool
    reasons: tuple[str, ...] = Field(min_length=1)
    llm_advisory_note: str | None = Field(default=None, max_length=512)


class PlanFeatureVector(BaseModel):
    """Comparable structural/semantic features extracted from an ExperimentPlan (A3.2)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    plan_id: PlanId
    model_family: str
    estimator_id: str
    numerical_steps: tuple[str, ...] = ()
    categorical_steps: tuple[str, ...] = ()
    feature_selector: str | None = None
    tuning_enabled: bool = True
    tuning_intensity: str = "light"
    primary_metric: str = ""
    validation_protocol: str = ""
    estimator_params_signature: str = "{}"
    missing_fields: tuple[str, ...] = ()


class PairwiseSimilarity(BaseModel):
    """Deterministic similarity comparison between two ExperimentPlans."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    plan_a_id: PlanId
    plan_b_id: PlanId
    similarity: float = Field(ge=0.0, le=1.0)
    is_exact_duplicate: bool
    is_near_duplicate: bool
    dimension_scores: dict[str, float] = Field(default_factory=dict)
    explanation: str = Field(min_length=1, max_length=512)


class DiversityAssessment(BaseModel):
    """Full A3.2 diversity and redundancy assessment across valid plans."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    near_duplicate_threshold: float = Field(ge=0.5, le=1.0)
    retained_plan_ids: tuple[PlanId, ...] = ()
    removed_duplicates: tuple[PairwiseSimilarity, ...] = ()
    pairwise_comparisons: tuple[PairwiseSimilarity, ...] = ()
    unique_model_families: tuple[str, ...] = ()
    diversity_score: float = Field(ge=0.0, le=1.0)


class CandidatePriorityScore(BaseModel):
    """Transparent deterministic priority breakdown (distinct from measured performance)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    plan_id: PlanId
    total_score: float
    suitability_score: float
    feasibility_score: float
    diversity_bonus: float
    resource_fit_score: float
    experience_advisory_score: float
    exploration_value_score: float
    llm_advisory_delta: float = 0.0
    rationale: str = Field(min_length=1, max_length=512)


class CandidateAllocation(BaseModel):
    """Proposed per-candidate execution allocation bounded by A1 global limits."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: CandidateId
    plan_id: PlanId
    priority_rank: int = Field(ge=1)
    timeout_seconds: float = Field(gt=0.0)
    max_trials: int = Field(ge=1)
    allocation_phase: str = Field(default="equal_initial", pattern=r"^(equal_initial|adjusted)$")
    remainder_policy_applied: str = Field(default="none", max_length=128)
    rationale: str = Field(min_length=1, max_length=512)


class ObservedCandidateEvidence(BaseModel):
    """Observed runtime evidence authorizing A3 equal-then-adjust reallocation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: CandidateId
    valid_evidence: bool
    observed_cost_seconds: float = Field(ge=0.0)
    observed_progress: float = Field(ge=0.0, le=1.0)
    feasible: bool = True
    primary_score: float | None = None
    reason: str = Field(default="Observed execution evidence", max_length=256)


class RejectedCandidateDecision(BaseModel):
    """Explains why a valid or invalid plan was excluded or deprioritized by A3."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    plan_id: PlanId
    stage: str = Field(min_length=1, max_length=64)
    reason: str = Field(min_length=1, max_length=512)
    duplicate_of_plan_id: PlanId | None = None


class TopUpRecommendation(BaseModel):
    """Option A bounded recommendation for at most one A1-authorized A2 top-up."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    recommended: bool
    additional_allowance: int = Field(default=0, ge=0, le=10)
    reason: str = Field(min_length=1, max_length=512)


class StoppingDecision(BaseModel):
    """Explicit stopping explanation emitted by A3."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stopped: bool
    stop_code: str = Field(min_length=2, max_length=64)
    reason: str = Field(min_length=1, max_length=512)


class CandidateSelectionResult(BaseModel):
    """Complete A3->A1 deterministic selection, priority, and equal-then-adjust result."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(
            schema_name="a3.candidate_selection",
            producer="A3",
        )
    )
    policy_version: str = Field(min_length=1, max_length=32)
    run_id: RunId
    correlation_id: CorrelationId
    dataset_reference: DatasetReference
    allocation_strategy: AllocationStrategyKind = AllocationStrategyKind.EQUAL_THEN_ADJUST
    target_candidate_count: int = Field(ge=0)
    selected_plans: tuple[ExperimentPlan, ...] = ()
    selected_candidate_ids: tuple[CandidateId, ...] = ()
    priorities: tuple[CandidatePriorityScore, ...] = ()
    allocations: tuple[CandidateAllocation, ...] = ()
    diversity_assessment: DiversityAssessment
    rejected_decisions: tuple[RejectedCandidateDecision, ...] = ()
    top_up_recommendation: TopUpRecommendation
    stopping_decision: StoppingDecision
    remaining_budget_summary: dict[str, float | int] = Field(default_factory=dict)
    created_at: UtcDatetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _validate_selection_invariants(self) -> CandidateSelectionResult:
        if self.metadata.schema_name != "a3.candidate_selection":
            raise ValueError(
                "CandidateSelectionResult metadata.schema_name must be 'a3.candidate_selection'"
            )
        if len(self.selected_plans) != len(self.selected_candidate_ids):
            raise ValueError("selected_plans and selected_candidate_ids lengths must match")
        if len(self.selected_plans) != len(self.allocations):
            raise ValueError("selected_plans and allocations lengths must match")
        return self
