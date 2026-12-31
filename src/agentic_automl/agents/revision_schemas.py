"""A4 — Typed contracts for outcome intake, failure diagnosis & two-path revision."""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentic_automl.agents.plan_schemas import ExperimentPlan, PlanConstraints
from agentic_automl.contracts import (
    CandidateId,
    ContractMetadata,
    CorrelationId,
    ErrorInfo,
    ExperimentId,
    PlanId,
    RunId,
    UtcDatetime,
    utc_now,
)
from agentic_automl.hpo import HPOSummaryResult
from agentic_automl.sandbox import ExecutionOutcomeStatus, SandboxExecutionResult
from agentic_automl.training import (
    CandidateExecutionEnvelope,
    TrainingJobStatus,
    TrainingResult,
)

OUTCOME_CONTRACT_VERSION = "1.0"
SUPPORTED_OUTCOME_VERSIONS: frozenset[str] = frozenset({OUTCOME_CONTRACT_VERSION})


class FailureClass(StrEnum):
    """Deterministic A4.1 failure and outcome classification taxonomy."""

    NONE_HEALTHY = "none_healthy"
    INVALID_CONFIGURATION = "invalid_configuration"
    VALIDATION_OR_SECURITY_REJECTED = "validation_or_security_rejected"
    TRANSIENT_INFRASTRUCTURE = "transient_infrastructure"
    RESOURCE_EXHAUSTION = "resource_exhaustion"
    TRAINING_FAILURE = "training_failure"
    OVERFITTING_DETECTED = "overfitting_detected"
    POOR_PERFORMANCE = "poor_performance"
    INCOMPLETE_OR_INVALID_EVIDENCE = "incomplete_or_invalid_evidence"
    CANCELLED = "cancelled"


class RevisionDecisionType(StrEnum):
    """Authoritative A4.2 revision decision options."""

    RETAIN = "retain"
    REFINE = "refine"
    REPLACE = "replace"
    STOP = "stop"


class RevisionRoutingPath(StrEnum):
    """Approved A4.4 two-path routing targets authorized by A1."""

    NONE = "none"
    PATH_A_TARGETED_ADJUSTMENT = "path_a_targeted_adjustment"
    PATH_B_NEW_STRATEGY = "path_b_new_strategy"


class ExperimentOutcomeInput(BaseModel):
    """Unified versioned A4 outcome intake wrapper preserving producer ownership (A4.1)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    outcome_version: str = Field(default=OUTCOME_CONTRACT_VERSION, min_length=1, max_length=32)
    run_id: RunId
    correlation_id: CorrelationId
    candidate_id: CandidateId
    plan_id: PlanId
    experiment_id: ExperimentId | None = None
    source_domain: str = Field(default="M1", pattern=r"^(M1|M2|P4)$")
    training_status: TrainingJobStatus | None = None
    sandbox_status: ExecutionOutcomeStatus | None = None
    estimator_id: str = Field(min_length=2, max_length=64)
    pipeline_config_hash: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    primary_metric_name: str | None = None
    primary_score: float | None = None
    train_primary_score: float | None = None
    overfit_gap: float | None = None
    overfit_warning: bool = False
    poor_performance: bool = False
    invalid_prediction_detected: bool = False
    duration_seconds: float = Field(default=0.0, ge=0.0)
    warnings: tuple[str, ...] = ()
    error: ErrorInfo | None = None
    correctable_hint: bool | None = None

    @classmethod
    def from_training_envelope(
        cls,
        envelope: CandidateExecutionEnvelope,
        *,
        plan_id: PlanId,
    ) -> ExperimentOutcomeInput:
        """Build an A4 outcome intake record from M1 CandidateExecutionEnvelope + P4 result."""
        tr: TrainingResult | None = envelope.training_result
        sbx: SandboxExecutionResult = envelope.sandbox_result
        if tr is not None:
            p_score = (
                tr.validation_metrics.primary_score
                if tr.validation_metrics is not None
                else None
            )
            if p_score is not None and not math.isfinite(p_score):
                p_score = None
            return cls(
                run_id=tr.run_id,
                correlation_id=tr.correlation_id,
                candidate_id=tr.candidate_id,
                plan_id=plan_id,
                experiment_id=tr.experiment_id,
                source_domain="M1",
                training_status=tr.status,
                sandbox_status=sbx.status,
                estimator_id=tr.estimator_id,
                pipeline_config_hash=tr.pipeline_config_hash,
                primary_metric_name=(
                    tr.metric_identity.metric_name if tr.metric_identity is not None else None
                ),
                primary_score=p_score,
                train_primary_score=tr.diagnostics.train_primary_mean,
                overfit_gap=tr.diagnostics.overfit_gap,
                overfit_warning=tr.diagnostics.overfit_warning,
                poor_performance=tr.diagnostics.poor_performance,
                invalid_prediction_detected=tr.diagnostics.invalid_prediction_detected,
                duration_seconds=tr.duration_seconds,
                warnings=(*tr.diagnostics.warnings, *tr.diagnostics.convergence_warnings),
                error=tr.error or sbx.error,
                correctable_hint=(
                    envelope.a4_feedback.correctable
                    if envelope.a4_feedback is not None
                    else None
                ),
            )

        return cls(
            run_id=sbx.run_id,
            correlation_id=sbx.correlation_id,
            candidate_id=sbx.candidate_id,
            plan_id=plan_id,
            source_domain="P4",
            sandbox_status=sbx.status,
            estimator_id="unknown_estimator",
            duration_seconds=(
                sbx.observed_metrics.duration_seconds if sbx.observed_metrics else 0.0
            ),
            error=sbx.error,
        )

    @classmethod
    def from_hpo_summary(
        cls,
        summary: HPOSummaryResult,
        *,
        plan_id: PlanId,
    ) -> ExperimentOutcomeInput:
        """Build an A4 outcome intake record from M2 HPOSummaryResult."""
        best_tr = summary.best_training_result
        if best_tr is not None:
            return cls(
                run_id=summary.run_id,
                correlation_id=summary.correlation_id,
                candidate_id=summary.base_candidate_id,
                plan_id=plan_id,
                experiment_id=summary.experiment_id,
                source_domain="M2",
                training_status=best_tr.status,
                estimator_id=summary.estimator_id,
                pipeline_config_hash=best_tr.pipeline_config_hash,
                primary_metric_name=summary.primary_metric,
                primary_score=summary.best_objective_value,
                train_primary_score=best_tr.diagnostics.train_primary_mean,
                overfit_gap=best_tr.diagnostics.overfit_gap,
                overfit_warning=best_tr.diagnostics.overfit_warning,
                poor_performance=best_tr.diagnostics.poor_performance,
                invalid_prediction_detected=best_tr.diagnostics.invalid_prediction_detected,
                duration_seconds=summary.duration_seconds,
                warnings=(
                    *best_tr.diagnostics.warnings,
                    *best_tr.diagnostics.convergence_warnings,
                ),
                error=best_tr.error,
                correctable_hint=(
                    summary.a4_feedback.correctable if summary.a4_feedback else None
                ),
            )

        first_err = next((t.error for t in summary.trials if t.error is not None), None)
        return cls(
            run_id=summary.run_id,
            correlation_id=summary.correlation_id,
            candidate_id=summary.base_candidate_id,
            plan_id=plan_id,
            experiment_id=summary.experiment_id,
            source_domain="M2",
            training_status=TrainingJobStatus.FIT_FAILED,
            estimator_id=summary.estimator_id,
            primary_metric_name=summary.primary_metric,
            primary_score=None,
            duration_seconds=summary.duration_seconds,
            error=first_err,
            correctable_hint=(
                summary.a4_feedback.correctable if summary.a4_feedback else True
            ),
        )


class FailureSignature(BaseModel):
    """Stable signature for detecting equivalent repeated failures across attempts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    signature_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    failure_class: FailureClass
    error_code: str | None = None
    estimator_id: str = Field(min_length=2, max_length=64)
    pipeline_config_hash: str | None = None
    key_reason: str = Field(min_length=1, max_length=256)


class OutcomeDiagnosis(BaseModel):
    """A4.1 evidence-linked diagnosis distinguishing invalid evidence from valid scores."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: RunId
    correlation_id: CorrelationId
    candidate_id: CandidateId
    plan_id: PlanId
    experiment_id: ExperimentId | None = None
    failure_class: FailureClass
    evaluation_evidence_valid: bool
    is_transient_infrastructure: bool = False
    is_correctable: bool = False
    failure_signature: FailureSignature | None = None
    evidence_refs: tuple[str, ...] = Field(min_length=1)
    summary: str = Field(min_length=1, max_length=512)
    llm_interpretation_note: str | None = Field(default=None, max_length=512)
    diagnosed_at: UtcDatetime = Field(default_factory=utc_now)


class PriorAttemptRecord(BaseModel):
    """Compact lineage entry recording one prior attempt for repeated-failure detection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    revision_number: int = Field(ge=0)
    candidate_id: CandidateId
    plan_id: PlanId
    estimator_id: str
    pipeline_config_hash: str | None = None
    failure_class: FailureClass
    signature_hash: str | None = None
    decision: RevisionDecisionType | None = None


class ProposedPlanChange(BaseModel):
    """Minimal, evidence-backed component change proposed under Path A (REFINE)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_dimension: str = Field(min_length=1, max_length=64)
    previous_value: str = Field(min_length=1, max_length=256)
    proposed_value: str = Field(min_length=1, max_length=256)
    evidence: str = Field(min_length=1, max_length=512)


class ReplacementGuidance(BaseModel):
    """Structured guidance passed to A2/A3 along Path B (REPLACE)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    constraints: PlanConstraints
    avoid_model_families: tuple[str, ...] = ()
    failure_summary: str = Field(min_length=1, max_length=512)


class RevisionProposal(BaseModel):
    """Versioned A4->A1 revision proposal preserving lineage and boundedness (A4.3)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="a4.revision_proposal", producer="A4")
    )
    proposal_id: str = Field(min_length=3, max_length=128)
    policy_version: str = Field(min_length=1, max_length=32)
    run_id: RunId
    correlation_id: CorrelationId
    original_candidate_id: CandidateId
    original_plan_id: PlanId
    original_experiment_id: ExperimentId | None = None
    revision_number: int = Field(ge=1)
    decision: RevisionDecisionType
    routing_path: RevisionRoutingPath
    diagnosis: OutcomeDiagnosis
    proposed_changes: tuple[ProposedPlanChange, ...] = ()
    revised_plan: ExperimentPlan | None = None
    replacement_guidance: ReplacementGuidance | None = None
    rationale: str = Field(min_length=3, max_length=1000)
    expected_benefit_estimate: str = Field(min_length=3, max_length=512)
    estimate_is_unmeasured: Literal[True] = True
    repeated_failure_detected: bool = False
    remaining_budget_seconds: float = Field(ge=0.0)
    remaining_revisions_allowed: int = Field(ge=0)
    prior_attempts: tuple[PriorAttemptRecord, ...] = ()
    stop_reason: str | None = Field(default=None, max_length=512)
    created_at: UtcDatetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _validate_proposal_invariants(self) -> RevisionProposal:
        if self.metadata.schema_name != "a4.revision_proposal":
            raise ValueError(
                "RevisionProposal metadata.schema_name must be 'a4.revision_proposal'"
            )
        if self.decision == RevisionDecisionType.REFINE:
            if self.routing_path != RevisionRoutingPath.PATH_A_TARGETED_ADJUSTMENT:
                raise ValueError("REFINE decision requires PATH_A_TARGETED_ADJUSTMENT")
            if self.revised_plan is None or not self.proposed_changes:
                raise ValueError("REFINE decision requires revised_plan and proposed_changes")
        elif self.decision == RevisionDecisionType.REPLACE:
            if self.routing_path != RevisionRoutingPath.PATH_B_NEW_STRATEGY:
                raise ValueError("REPLACE decision requires PATH_B_NEW_STRATEGY")
            if self.revised_plan is not None:
                raise ValueError(
                    "REPLACE proposal must route through A2/A3 rather than supplying revised_plan"
                )
            if self.replacement_guidance is None:
                raise ValueError("REPLACE decision requires replacement_guidance")
        elif self.decision == RevisionDecisionType.STOP:
            if self.routing_path != RevisionRoutingPath.NONE:
                raise ValueError("STOP decision requires routing_path=NONE")
            if not self.stop_reason:
                raise ValueError("STOP decision requires an explicit stop_reason")
        elif self.decision == RevisionDecisionType.RETAIN and (
            self.routing_path != RevisionRoutingPath.NONE
        ):
            raise ValueError("RETAIN decision requires routing_path=NONE")
        return self
