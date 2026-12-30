"""F3-composed typed schemas, settings, and protocols for D3 Task Understanding."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import SettingsConfigDict

from agentic_automl.config import DomainSettingsBase
from agentic_automl.contracts import (
    ContractMetadata,
    DatasetReference,
    ErrorCategory,
    ErrorInfo,
    ErrorSeverity,
    PrivacyDecisionReference,
    RequestId,
    RunId,
    TaskId,
    UtcDatetime,
    utc_now,
)
from agentic_automl.data.profile_schemas import AccuracyLabel
from agentic_automl.data.schemas import DecisionSource, SupportedTaskHint


class D3TaskSettings(DomainSettingsBase):
    """Typed D3 configurable deterministic thresholds for complexity and suitability."""

    model_config = SettingsConfigDict(
        env_prefix="AGENTIC_AUTOML_TASK_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
        validate_default=True,
        frozen=True,
    )

    rule_version: str = Field(default="d3-1.0", min_length=1, max_length=32)
    min_rows_for_modeling: int = Field(default=10, ge=2, le=10_000)
    small_dataset_rows: int = Field(default=500, ge=10, le=100_000)
    large_dataset_rows: int = Field(default=50_000, ge=1_000, le=10_000_000)
    medium_feature_count: int = Field(default=30, ge=2, le=5_000)
    high_feature_count: int = Field(default=100, ge=5, le=50_000)
    max_target_missing_warning_pct: float = Field(default=5.0, ge=0.0, lt=100.0)
    max_target_missing_block_pct: float = Field(default=50.0, gt=0.0, le=100.0)
    classification_high_cardinality_max_classes: int = Field(default=50, ge=2, le=10_000)
    classification_suspect_continuous_unique_ratio: float = Field(default=0.5, gt=0.0, le=1.0)
    regression_min_unique_values: int = Field(default=5, ge=2, le=1_000)
    imbalance_high_ratio: float = Field(default=10.0, gt=1.0, le=10_000.0)
    complexity_medium_score_threshold: int = Field(default=3, ge=1, le=50)
    complexity_high_score_threshold: int = Field(default=6, ge=2, le=100)
    uncertainty_medium_score_threshold: int = Field(default=2, ge=1, le=50)
    uncertainty_high_score_threshold: int = Field(default=4, ge=2, le=100)


class TaskType(StrEnum):
    """Interpreted MVP supervised task types and unresolved/blocked states."""

    BINARY_CLASSIFICATION = "binary_classification"
    MULTICLASS_CLASSIFICATION = "multiclass_classification"
    REGRESSION = "regression"
    AMBIGUOUS = "ambiguous"
    UNSUPPORTED = "unsupported"
    UNRESOLVED = "unresolved"


class TargetSuitabilityStatus(StrEnum):
    """Target suitability outcomes required by D3.2."""

    SUITABLE = "suitable"
    SUITABLE_WITH_WARNINGS = "suitable_with_warnings"
    REQUIRES_CLARIFICATION = "requires_clarification"
    UNSUITABLE = "unsuitable"


class ComplexityLevel(StrEnum):
    """Deterministic Low/Medium/High task/dataset complexity classification."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class UncertaintyLevel(StrEnum):
    """Distinct Low/Medium/High planning uncertainty level."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class PlanningReadiness(StrEnum):
    """Strict D3 planning-readiness gate outcomes."""

    READY = "ready"
    READY_WITH_WARNINGS = "ready_with_warnings"
    BLOCKED = "blocked"


class ExplorationScope(StrEnum):
    """Guidance hint for downstream adaptive planning breadth."""

    NARROW = "narrow"
    BALANCED = "balanced"
    BROAD = "broad"


class TaskErrorCode(StrEnum):
    """Normalized D3 error codes mapped onto F3 ErrorInfo."""

    DATASET_VERSION_MISMATCH = "D3.DATASET_VERSION_MISMATCH"
    TARGET_MISMATCH = "D3.TARGET_MISMATCH"
    STALE_ASSESSMENT = "D3.STALE_ASSESSMENT"
    PRIVACY_CONTEXT_REQUIRED = "D3.PRIVACY_CONTEXT_REQUIRED"
    BLOCKED_ASSESSMENT = "D3.BLOCKED_ASSESSMENT"


def make_task_error(
    code: TaskErrorCode,
    message: str,
    *,
    category: ErrorCategory,
    severity: ErrorSeverity = ErrorSeverity.ERROR,
    retryable: bool = False,
    details: Mapping[str, Any] | None = None,
    cause: ErrorInfo | None = None,
) -> ErrorInfo:
    """Construct a privacy-safe F3 ErrorInfo envelope owned by D3."""
    return ErrorInfo(
        metadata=ContractMetadata(schema_name="f3.error_info", producer="D3"),
        code=code.value,
        category=category,
        severity=severity,
        message=message,
        retryable=retryable,
        details=dict(details) if details is not None else {},
        producer="D3",
        cause=cause,
    )


class ObjectiveClarificationResult(BaseModel):
    """Advisory structured interpretation from optional D4-sanitized LLM assistance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    suggested_task_hint: SupportedTaskHint = SupportedTaskHint.UNSPECIFIED
    clarification_note: str = Field(min_length=1, max_length=512)
    still_ambiguous: bool = True
    suggested_questions: tuple[str, ...] = ()


class SanitizedObjectiveClarifier(Protocol):
    """Optional LLM clarifier interface strictly gated by D4-sanitized context."""

    def clarify_objective(
        self,
        *,
        objective_text: str,
        sanitized_context: Mapping[str, Any],
        privacy_decision: PrivacyDecisionReference,
    ) -> ObjectiveClarificationResult: ...


class TaskInterpretation(BaseModel):
    """D3.1 task-type understanding output."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    objective_original: str = Field(min_length=1, max_length=4000)
    task_type: TaskType
    requested_hint: SupportedTaskHint
    source: DecisionSource
    evidence: tuple[str, ...] = Field(min_length=1)
    conflicts: tuple[str, ...] = ()
    used_llm_assistance: bool = False
    llm_assistance_note: str | None = Field(default=None, max_length=512)


class TargetSuitabilityReport(BaseModel):
    """D3.2 confirmed-target suitability report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_column: str = Field(min_length=1, max_length=256)
    status: TargetSuitabilityStatus
    target_accuracy_label: AccuracyLabel
    evidence: tuple[str, ...] = Field(min_length=1)
    warnings: tuple[str, ...] = ()
    blocking_issues: tuple[str, ...] = ()


class DifficultyIndicator(BaseModel):
    """Measurable dataset/task difficulty factor derived from D2 & F1 evidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    indicator_name: str = Field(min_length=1, max_length=64)
    level: ComplexityLevel
    evidence: str = Field(min_length=1, max_length=512)
    source: str = Field(min_length=2, max_length=32)


class ComplexityAssessment(BaseModel):
    """D3.3 deterministic rule-based complexity classification distinct from uncertainty."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    level: ComplexityLevel
    rule_version: str = Field(min_length=1, max_length=32)
    indicators: tuple[DifficultyIndicator, ...] = Field(min_length=1)
    contributing_rules: tuple[str, ...] = Field(min_length=1)
    caveat: str = Field(
        default=(
            "Complexity reflects dataset/task planning demands, not guaranteed model quality "
            "or execution cost."
        ),
        min_length=1,
        max_length=256,
    )


class UncertaintyAssessment(BaseModel):
    """D3.4 evidence-based planning uncertainty distinct from complexity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    level: UncertaintyLevel
    reasons: tuple[str, ...] = Field(min_length=1)
    affected_accuracy_labels: tuple[AccuracyLabel, ...] = ()


class DownstreamPlanningGuidance(BaseModel):
    """D3.5 actionable planning guidance released ONLY when planning_readiness != BLOCKED."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_type: TaskType
    confirmed_target_column: str = Field(min_length=1, max_length=256)
    exploration_scope: ExplorationScope
    complexity_level: ComplexityLevel
    uncertainty_level: UncertaintyLevel
    recommended_metric_hint: str | None = Field(default=None, max_length=64)
    evaluation_considerations: tuple[str, ...] = ()
    preprocessing_considerations: tuple[str, ...] = ()
    leakage_review_columns: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


class TaskUnderstandingAssessment(BaseModel):
    """F3-composed authoritative D3 Task Understanding & Complexity Assessment."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="d3.task_understanding", producer="D3")
    )
    assessment_id: str = Field(min_length=3, max_length=128)
    request_id: RequestId
    run_id: RunId | None = None
    task_id: TaskId | None = None
    dataset_reference: DatasetReference
    profile_id: str = Field(min_length=3, max_length=128)
    rule_version: str = Field(min_length=1, max_length=32)
    assessed_at: UtcDatetime = Field(default_factory=utc_now)
    supersedes_assessment_id: str | None = Field(default=None, min_length=3, max_length=128)
    task_interpretation: TaskInterpretation
    target_suitability: TargetSuitabilityReport
    complexity: ComplexityAssessment
    uncertainty: UncertaintyAssessment
    planning_readiness: PlanningReadiness
    is_planning_ready: bool
    block_reasons: tuple[str, ...] = ()
    required_user_actions: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    planning_guidance: DownstreamPlanningGuidance | None = None

    @model_validator(mode="after")
    def _validate_readiness_gate_invariants(self) -> TaskUnderstandingAssessment:
        if self.metadata.schema_name != "d3.task_understanding":
            raise ValueError(
                "TaskUnderstandingAssessment schema_name must be 'd3.task_understanding'"
            )
        if self.planning_readiness == PlanningReadiness.BLOCKED:
            if self.is_planning_ready:
                raise ValueError("Blocked assessment cannot have is_planning_ready=True")
            if self.planning_guidance is not None:
                raise ValueError("Blocked assessment must not release planning_guidance")
            if not self.block_reasons:
                raise ValueError("Blocked assessment must include non-empty block_reasons")
        else:
            if not self.is_planning_ready:
                raise ValueError("Ready assessment must have is_planning_ready=True")
            if self.planning_guidance is None:
                raise ValueError("Ready assessment must include planning_guidance")
            if self.target_suitability.status not in {
                TargetSuitabilityStatus.SUITABLE,
                TargetSuitabilityStatus.SUITABLE_WITH_WARNINGS,
            }:
                raise ValueError(
                    "Ready assessment requires SUITABLE or SUITABLE_WITH_WARNINGS target"
                )
        return self
