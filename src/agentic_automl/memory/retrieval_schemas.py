"""E2 Typed schemas for structured retrieval, bounded case ranking, and extracted knowledge."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agentic_automl.contracts import ContractMetadata, ErrorInfo, UtcDatetime, utc_now
from agentic_automl.memory.schemas import (
    ArtifactAvailabilityState,
    EvaluationStage,
    ExperimentArtifactRecord,
    FailureCategory,
    MemoryAccessContext,
    MemoryPrivacyScope,
    SafeDatasetDescriptor,
    assert_memory_safe_text,
)


class RetrievalStatus(StrEnum):
    """Explicit retrieval outcome distinguishing matches, weak matches, no history & outages."""

    MATCHED = "matched"
    WEAK_MATCH = "weak_match"
    NO_HISTORY = "no_history"
    NO_RELEVANT_MATCH = "no_relevant_match"
    UNAVAILABLE = "unavailable"


class EvidenceType(StrEnum):
    """E2.3 strict distinction between direct observations, patterns, and explanations."""

    OBSERVED_RESULT = "observed_result"
    RECURRING_PATTERN = "recurring_pattern"
    POSSIBLE_EXPLANATION = "possible_explanation"


class EvidenceStrength(StrEnum):
    """Qualified strength of extracted historical evidence."""

    STRONG = "strong"
    MODERATE = "moderate"
    WEAK = "weak"
    CONFLICTING = "conflicting"


class KnowledgeCategory(StrEnum):
    """Categories of compact reusable knowledge extracted by E2."""

    SUCCESSFUL_STRATEGY = "successful_strategy"
    FAILURE_CAUTION = "failure_caution"
    PREPROCESSING_PATTERN = "preprocessing_pattern"
    RESOURCE_OBSERVATION = "resource_observation"
    CONTRADICTORY_OUTCOME = "contradictory_outcome"


class ExperienceQuery(BaseModel):
    """Structured E2 retrieval request grounded in current task & safe dataset profile."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    task_type: str = Field(min_length=2, max_length=64)
    dataset_descriptor: SafeDatasetDescriptor
    primary_metric: str | None = Field(default=None, max_length=64)
    validation_protocol: str | None = Field(default=None, max_length=64)
    max_budget_seconds: float | None = Field(default=None, gt=0.0)
    preferred_estimators: tuple[str, ...] = ()
    access_context: MemoryAccessContext = Field(default_factory=MemoryAccessContext)
    max_cases: int | None = Field(default=None, ge=1, le=50)
    include_final_test: Literal[False] = False


class CompatibilityDimension(BaseModel):
    """Transparent compatibility score and explanation for one structured dimension."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dimension: str = Field(min_length=2, max_length=64)
    score: float = Field(ge=0.0, le=1.0)
    weight: float = Field(ge=0.0, le=1.0)
    explanation: str = Field(min_length=1, max_length=256)


class CaseMetricSummary(BaseModel):
    """Pre-selection evaluation metric summary preserved with full provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_id: str | None = None
    candidate_id: str | None = None
    estimator_id: str | None = None
    metric_name: str
    metric_value: float
    direction: str
    evaluation_stage: EvaluationStage
    split_identity: str
    evaluation_protocol: str

    @field_validator("evaluation_stage")
    @classmethod
    def _reject_final_test(cls, value: EvaluationStage) -> EvaluationStage:
        if value == EvaluationStage.FINAL_TEST:
            raise ValueError("FINAL_TEST metrics must not enter E2 retrieval payloads")
        return value


class CaseFailureSummary(BaseModel):
    """Concise safe failure summary linked to a historical run/candidate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    failure_id: str
    failure_category: FailureCategory
    estimator_id: str | None = None
    error_code: str | None = None
    diagnostic_summary: str = Field(min_length=3, max_length=512)

    @field_validator("diagnostic_summary")
    @classmethod
    def _validate_safe_summary(cls, value: str) -> str:
        return assert_memory_safe_text(value, field_name="case_failure.diagnostic_summary")


class RetrievedCase(BaseModel):
    """Ranked historical experiment case returned by E2.2 with explicit matches & diffs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    task_type: str
    lifecycle_status: str
    outcome_kind: str = Field(pattern=r"^(success|partial|failure|inconclusive)$")
    dataset_id: str
    dataset_version: str
    dataset_reference_available: bool
    privacy_scope: MemoryPrivacyScope
    relevance_score: float = Field(ge=0.0, le=1.0)
    evidence_completeness: float = Field(ge=0.0, le=1.0)
    compatibility_breakdown: tuple[CompatibilityDimension, ...] = ()
    matches: tuple[str, ...] = ()
    mismatches: tuple[str, ...] = ()
    caveats: tuple[str, ...] = ()
    relevance_rationale: str = Field(min_length=3, max_length=512)
    estimators_tried: tuple[str, ...] = ()
    preprocessing_steps: tuple[str, ...] = ()
    pre_selection_metrics: tuple[CaseMetricSummary, ...] = ()
    failures: tuple[CaseFailureSummary, ...] = ()
    measured_duration_seconds: float | None = Field(default=None, ge=0.0)
    artifact_refs: tuple[ExperimentArtifactRecord, ...] = ()
    unavailable_artifact_count: int = Field(default=0, ge=0)
    source_experiment_ids: tuple[str, ...] = ()


class ExtractedKnowledgeItem(BaseModel):
    """Evidence-qualified, provenance-linked knowledge item extracted by E2.3."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    experience_id: str = Field(min_length=3, max_length=128)
    category: KnowledgeCategory
    evidence_type: EvidenceType
    evidence_strength: EvidenceStrength
    title: str = Field(min_length=3, max_length=256)
    summary: str = Field(min_length=3, max_length=1000)
    estimator_id: str | None = Field(default=None, max_length=64)
    model_family: str | None = Field(default=None, max_length=64)
    preprocessing_steps: tuple[str, ...] = ()
    hyperparameters: dict[str, object] = Field(default_factory=dict)
    failure_category: FailureCategory | None = None
    applicable_task_types: tuple[str, ...] = ()
    applicable_conditions: tuple[str, ...] = ()
    observed_metric_name: str | None = None
    observed_metric_value: float | None = None
    observed_metric_direction: str | None = None
    evaluation_stage: EvaluationStage | None = None
    evaluation_protocol: str | None = None
    split_identity: str | None = None
    measured_duration_seconds: float | None = Field(default=None, ge=0.0)
    supporting_run_ids: tuple[str, ...] = ()
    supporting_experiment_ids: tuple[str, ...] = ()
    contradictory_run_ids: tuple[str, ...] = ()
    contradictory_experiment_ids: tuple[str, ...] = ()
    support_count: int = Field(default=1, ge=0)
    contradiction_count: int = Field(default=0, ge=0)
    limitations: tuple[str, ...] = ()
    privacy_scope: MemoryPrivacyScope = MemoryPrivacyScope.PRIVATE
    sanitized_verified: bool = False
    artifact_availability: ArtifactAvailabilityState = ArtifactAvailabilityState.UNKNOWN

    @field_validator("evaluation_stage")
    @classmethod
    def _reject_final_test(cls, value: EvaluationStage | None) -> EvaluationStage | None:
        if value == EvaluationStage.FINAL_TEST:
            raise ValueError("FINAL_TEST stage is forbidden in E2 extracted knowledge")
        return value

    @field_validator("title", "summary")
    @classmethod
    def _validate_safe_text(cls, value: str) -> str:
        return assert_memory_safe_text(value, field_name="knowledge_item")


class ExperienceRetrievalResult(BaseModel):
    """Complete E2 output contract delivered to E3 (never fabricates evidence)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(
            schema_name="e2.experience_retrieval", producer="E2"
        )
    )
    status: RetrievalStatus
    query_task_type: str
    total_permitted_runs_scanned: int = Field(default=0, ge=0)
    cases: tuple[RetrievedCase, ...] = ()
    knowledge_items: tuple[ExtractedKnowledgeItem, ...] = ()
    weak_match_only: bool = False
    no_match_reason: str | None = Field(default=None, max_length=512)
    limitations: tuple[str, ...] = ()
    final_test_excluded: Literal[True] = True
    error: ErrorInfo | None = None
    retrieved_at: UtcDatetime = Field(default_factory=utc_now)
