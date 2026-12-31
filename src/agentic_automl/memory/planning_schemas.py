"""E3 Typed schemas for applicability assessment, bounded hints, signals, and traces."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentic_automl.agents.plan_schemas import ExperienceAdvisoryRef
from agentic_automl.contracts import ContractMetadata, UtcDatetime, utc_now
from agentic_automl.memory.retrieval_schemas import EvidenceStrength, RetrievalStatus
from agentic_automl.memory.schemas import ExperienceInfluenceRecord, FailureCategory


class InfluenceLevel(StrEnum):
    """E3.1 recommended influence tier from structured applicability assessment."""

    STRONG = "strong"
    CAUTIOUS = "cautious"
    IGNORE = "ignore"


class ApplicabilityAssessment(BaseModel):
    """Transparent multi-dimension applicability assessment for one E2 knowledge item."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    experience_id: str = Field(min_length=3, max_length=128)
    source_experiment_ids: tuple[str, ...] = ()
    task_compatible: bool
    dataset_compatible: bool
    pipeline_compatible: bool
    evaluation_compatible: bool
    constraint_compatible: bool
    resource_compatible: bool
    evidence_quality_ok: bool
    has_conflict: bool = False
    applicability_score: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    recommended_influence: InfluenceLevel
    matches: tuple[str, ...] = ()
    differences: tuple[str, ...] = ()
    caveats: tuple[str, ...] = ()
    rationale: str = Field(min_length=3, max_length=512)


class A2GenerationHint(BaseModel):
    """E3.2 bounded advisory hint delivered to A2 without taking over plan generation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hint_id: str = Field(min_length=3, max_length=128)
    experience_id: str = Field(min_length=3, max_length=128)
    source_experiment_ids: tuple[str, ...] = ()
    hint_kind: str = Field(
        pattern=r"^(strategy_seed|preprocessing_hint|hyperparameter_seed|failure_caution|alternative_exploration)$"
    )
    estimator_id: str | None = Field(default=None, max_length=64)
    model_family: str | None = Field(default=None, max_length=64)
    preprocessing_steps: tuple[str, ...] = ()
    hyperparameters: dict[str, object] = Field(default_factory=dict)
    influence_level: InfluenceLevel
    applicability_score: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=3, max_length=512)
    caveats: tuple[str, ...] = ()
    advisory_only: Literal[True] = True

    def to_a2_advisory_ref(self) -> ExperienceAdvisoryRef:
        """Convert this E3 hint into A2's native ExperienceAdvisoryRef contract."""
        src_id = (
            self.source_experiment_ids[0]
            if self.source_experiment_ids and len(self.source_experiment_ids[0]) >= 3
            else self.experience_id
        )
        est_tag = f"estimator={self.estimator_id}; " if self.estimator_id else ""
        note = f"[{self.hint_kind}|{self.influence_level.value}] {est_tag}{self.rationale}"
        return ExperienceAdvisoryRef(
            source_experiment_id=src_id[:128],
            similarity_score=self.applicability_score,
            note=note[:512],
            advisory_only=True,
        )


class A3PrioritizationSignal(BaseModel):
    """E3.3 bounded evidence-qualified signal for A3 prioritization (never sets budgets)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    signal_id: str = Field(min_length=3, max_length=128)
    experience_id: str = Field(min_length=3, max_length=128)
    source_experiment_ids: tuple[str, ...] = ()
    estimator_id: str = Field(min_length=2, max_length=64)
    model_family: str | None = Field(default=None, max_length=64)
    relevance_score: float = Field(ge=0.0, le=1.0)
    risk_score: float = Field(ge=0.0, le=1.0)
    prior_success_count: int = Field(default=0, ge=0)
    prior_failure_count: int = Field(default=0, ge=0)
    observed_duration_seconds: float | None = Field(default=None, ge=0.0)
    evidence_strength: EvidenceStrength
    influence_level: InfluenceLevel
    suggested_priority_delta: float = Field(ge=-0.08, le=0.08)
    preserve_alternatives: bool = True
    never_overrides_budget: Literal[True] = True
    caveats: tuple[str, ...] = ()


class A4RevisionContextSignal(BaseModel):
    """E3.3 historical context provided to A4 without duplicating A4's revision engine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    signal_id: str = Field(min_length=3, max_length=128)
    experience_id: str = Field(min_length=3, max_length=128)
    source_experiment_ids: tuple[str, ...] = ()
    estimator_id: str | None = Field(default=None, max_length=64)
    failure_category: FailureCategory | None = None
    suggested_alternatives: tuple[str, ...] = ()
    caution_note: str = Field(min_length=3, max_length=512)
    influence_level: InfluenceLevel
    advisory_only: Literal[True] = True


class ExperiencePlanningBundle(BaseModel):
    """Complete E3 output bundle consumed by A1/A2/A3/A4 with full influence traceability."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(
            schema_name="e3.planning_bundle", producer="E3"
        )
    )
    run_id: str
    memory_mode: str = Field(
        pattern=r"^(active|ablation_disabled|fallback_no_history|fallback_unavailable|fallback_no_match)$"
    )
    ablation_disabled: bool = False
    preserve_extra_exploration: bool = True
    retrieval_status: RetrievalStatus | None = None
    applicability_assessments: tuple[ApplicabilityAssessment, ...] = ()
    a2_hints: tuple[A2GenerationHint, ...] = ()
    a2_advisory_refs: tuple[ExperienceAdvisoryRef, ...] = ()
    a3_signals: tuple[A3PrioritizationSignal, ...] = ()
    a4_revision_signals: tuple[A4RevisionContextSignal, ...] = ()
    influence_traces: tuple[ExperienceInfluenceRecord, ...] = ()
    limitations: tuple[str, ...] = ()
    final_test_excluded: Literal[True] = True
    generated_at: UtcDatetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _validate_ablation_invariants(self) -> ExperiencePlanningBundle:
        if self.ablation_disabled and (
            self.a2_hints or self.a2_advisory_refs or self.a3_signals or self.a4_revision_signals
        ):
            raise ValueError("Ablation-disabled bundle must emit zero experience hints/signals")
        return self
