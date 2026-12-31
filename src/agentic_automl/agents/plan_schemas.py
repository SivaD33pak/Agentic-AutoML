"""A2.2 — Typed, versioned ExperimentPlan schemas, provenance, and P1 conversion."""

from __future__ import annotations

import json
import re
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from agentic_automl.agents.errors import AgentError, AgentErrorCode, make_agent_error
from agentic_automl.contracts import (
    BudgetReference,
    CandidateId,
    ContractMetadata,
    CorrelationId,
    DatasetReference,
    ErrorCategory,
    ErrorInfo,
    PlanId,
    RequestId,
    RunId,
    TaskId,
    UtcDatetime,
    utc_now,
)
from agentic_automl.pipelines import (
    ColumnGroupSpec,
    EstimatorSpec,
    PipelineSpecification,
    PipelineTaskType,
    PreprocessingSpec,
    StepSpec,
)
from agentic_automl.training import MetricDirection

EXPERIMENT_PLAN_SCHEMA_VERSION = "1.0"
SUPPORTED_PLAN_SCHEMA_VERSIONS: frozenset[str] = frozenset({EXPERIMENT_PLAN_SCHEMA_VERSION})

_CODE_INJECTION_RE = re.compile(
    r"(__import__|exec\s*\(|eval\s*\(|subprocess\.|os\.system|compile\s*\(|open\s*\()",
    re.IGNORECASE,
)


def _reject_executable_code(value: str, *, field_name: str) -> str:
    if _CODE_INJECTION_RE.search(value):
        raise ValueError(f"{field_name} must not contain executable code constructs")
    return value


class TuningIntensity(StrEnum):
    """Supported declarative tuning intensities mapped to bounded M2 budgets."""

    NONE = "none"
    LIGHT = "light"
    MODERATE = "moderate"
    THOROUGH = "thorough"


class ExperienceAdvisoryRef(BaseModel):
    """Advisory reference to retrieved E2/E3 prior experience (never a guarantee)."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    source_experiment_id: str = Field(min_length=3, max_length=128)
    similarity_score: float = Field(ge=0.0, le=1.0)
    note: str = Field(min_length=1, max_length=512)
    advisory_only: Literal[True] = True


class PlanPreprocessingStrategy(BaseModel):
    """Declarative preprocessing strategy referencing allowlisted P1 steps."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    enabled: bool = True
    numerical_steps: tuple[StepSpec, ...] = ()
    categorical_steps: tuple[StepSpec, ...] = ()
    rationale: str = Field(min_length=3, max_length=1000)

    @field_validator("rationale")
    @classmethod
    def _validate_rationale(cls, value: str) -> str:
        return _reject_executable_code(value, field_name="preprocessing.rationale")


class PlanFeatureStrategy(BaseModel):
    """Declarative feature-processing / selection strategy referencing P1 steps."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    feature_selection: StepSpec | None = None
    rationale: str = Field(min_length=3, max_length=1000)

    @field_validator("rationale")
    @classmethod
    def _validate_rationale(cls, value: str) -> str:
        return _reject_executable_code(value, field_name="feature_processing.rationale")


class PlanModelStrategy(BaseModel):
    """Declarative model family and P1 estimator specification."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    model_family: str = Field(min_length=2, max_length=64)
    estimator: EstimatorSpec
    rationale: str = Field(min_length=3, max_length=1000)

    @field_validator("model_family", "rationale")
    @classmethod
    def _validate_text(cls, value: str) -> str:
        return _reject_executable_code(value, field_name="model")


class PlanTuningIntent(BaseModel):
    """Declarative HPO search-space intent executed later by M2."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    enabled: bool = True
    intensity: TuningIntensity = TuningIntensity.LIGHT
    suggested_max_trials: int = Field(default=5, ge=1, le=200)
    sampler: str = Field(default="tpe", pattern=r"^(tpe|random)$")
    param_focus: tuple[str, ...] = ()
    rationale: str = Field(min_length=3, max_length=1000)

    @field_validator("rationale")
    @classmethod
    def _validate_rationale(cls, value: str) -> str:
        return _reject_executable_code(value, field_name="tuning.rationale")


class PlanEvaluationStrategy(BaseModel):
    """Declarative validation and primary-metric configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    primary_metric: str = Field(min_length=2, max_length=64)
    direction: MetricDirection
    validation_protocol: str = Field(
        default="stratified_kfold",
        pattern=r"^(holdout|stratified_holdout|kfold|stratified_kfold)$",
    )
    cv_folds: int = Field(default=5, ge=2, le=20)
    metric_rationale: str = Field(min_length=3, max_length=1000)

    @field_validator("metric_rationale")
    @classmethod
    def _validate_rationale(cls, value: str) -> str:
        return _reject_executable_code(value, field_name="evaluation.metric_rationale")


class PlanProvenance(BaseModel):
    """Traceable provenance linking an ExperimentPlan to upstream artifacts & lineage."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    profile_id: str = Field(min_length=3, max_length=128)
    assessment_id: str = Field(min_length=3, max_length=128)
    privacy_decision_id: str = Field(min_length=3, max_length=128)
    registry_version: str = Field(min_length=1, max_length=32)
    generation_source: str = Field(default="llm", pattern=r"^(llm|deterministic|corrected)$")
    generation_attempt: int = Field(default=1, ge=1)
    correction_count: int = Field(default=0, ge=0)
    experience_refs: tuple[ExperienceAdvisoryRef, ...] = ()
    predicted_potential_note: str = Field(
        default=(
            "Expected suitability is a planning hypothesis, not measured validation performance."
        ),
        min_length=3,
        max_length=512,
    )
    created_at: UtcDatetime = Field(default_factory=utc_now)


class ExperimentPlan(BaseModel):
    """A2-owned declarative, dataset-grounded experiment strategy plan (A2.2)."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(
            schema_name="a2.experiment_plan",
            producer="A2",
        )
    )
    schema_version: str = Field(default=EXPERIMENT_PLAN_SCHEMA_VERSION, min_length=1, max_length=32)
    plan_id: PlanId
    plan_version: int = Field(default=1, ge=1)
    parent_plan_id: PlanId | None = None
    run_id: RunId | None = None
    task_id: TaskId | None = None
    request_id: RequestId
    correlation_id: CorrelationId
    objective_reference: str = Field(min_length=1, max_length=1000)
    task_type: PipelineTaskType
    dataset_reference: DatasetReference
    target_column: str = Field(min_length=1, max_length=256)
    columns: ColumnGroupSpec
    preprocessing: PlanPreprocessingStrategy
    feature_processing: PlanFeatureStrategy
    model: PlanModelStrategy
    tuning: PlanTuningIntent
    evaluation: PlanEvaluationStrategy
    assumptions: tuple[str, ...] = Field(min_length=1)
    constraints: tuple[str, ...] = ()
    rationale: str = Field(min_length=3, max_length=2000)
    provenance: PlanProvenance

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        if value not in SUPPORTED_PLAN_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported experiment plan schema_version '{value}'; "
                f"supported={sorted(SUPPORTED_PLAN_SCHEMA_VERSIONS)}"
            )
        return value

    @field_validator("rationale", "objective_reference")
    @classmethod
    def _validate_plan_text(cls, value: str) -> str:
        return _reject_executable_code(value, field_name="experiment_plan")

    @model_validator(mode="after")
    def _validate_plan_invariants(self) -> ExperimentPlan:
        if self.metadata.schema_name != "a2.experiment_plan":
            raise ValueError("ExperimentPlan metadata.schema_name must be 'a2.experiment_plan'")
        if self.plan_version > 1 and self.parent_plan_id is None:
            raise ValueError("Corrected or revised plan (plan_version > 1) requires parent_plan_id")
        all_feats = set(self.columns.numerical_columns) | set(self.columns.categorical_columns)
        if self.target_column in all_feats:
            raise ValueError("target_column must not appear in feature columns")
        for assumption in self.assumptions:
            _reject_executable_code(assumption, field_name="assumptions")
        return self

    def to_pipeline_specification(
        self,
        candidate_id: CandidateId,
        *,
        run_id: RunId | None = None,
        task_id: TaskId | None = None,
        random_state: int | None = 42,
    ) -> PipelineSpecification:
        """Convert this declarative ExperimentPlan into a P1 PipelineSpecification."""
        return PipelineSpecification(
            candidate_id=candidate_id,
            run_id=run_id if run_id is not None else self.run_id,
            task_id=task_id if task_id is not None else self.task_id,
            dataset_reference=self.dataset_reference,
            target_column=self.target_column,
            task_type=self.task_type,
            columns=self.columns,
            preprocessing=PreprocessingSpec(
                enabled=self.preprocessing.enabled,
                numerical_steps=self.preprocessing.numerical_steps,
                categorical_steps=self.preprocessing.categorical_steps,
                feature_selection=self.feature_processing.feature_selection,
            ),
            estimator=self.model.estimator,
            random_state=random_state,
        )


def parse_experiment_plan_json(raw_json: str) -> ExperimentPlan:
    """Safely deserialize an ExperimentPlan JSON document with explicit version rejection."""
    try:
        raw_obj = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise AgentError(
            make_agent_error(
                AgentErrorCode.INVALID_PLAN,
                f"Malformed ExperimentPlan JSON: {exc}",
                category=ErrorCategory.CONTRACT,
            )
        ) from exc

    if not isinstance(raw_obj, dict):
        raise AgentError(
            make_agent_error(
                AgentErrorCode.INVALID_PLAN,
                "ExperimentPlan JSON root must be an object",
                category=ErrorCategory.CONTRACT,
            )
        )
    version = raw_obj.get("schema_version")
    if not isinstance(version, str) or version not in SUPPORTED_PLAN_SCHEMA_VERSIONS:
        raise AgentError(
            make_agent_error(
                AgentErrorCode.UNSUPPORTED_PLAN_VERSION,
                f"Unsupported ExperimentPlan schema_version '{version}'",
                category=ErrorCategory.CONTRACT,
                details={
                    "received_version": str(version),
                    "supported_versions": sorted(SUPPORTED_PLAN_SCHEMA_VERSIONS),
                },
            )
        )
    try:
        return ExperimentPlan.model_validate(raw_obj)
    except ValidationError as exc:
        raise AgentError(
            make_agent_error(
                AgentErrorCode.INVALID_PLAN,
                "ExperimentPlan schema validation failed",
                category=ErrorCategory.VALIDATION,
                details={"issue_count": len(exc.errors())},
            )
        ) from exc


class PlanValidationIssue(BaseModel):
    """Structured A2.3 validation issue identifying rule, component, and correctability."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_code: str = Field(min_length=3, max_length=64)
    field_path: str = Field(min_length=1, max_length=128)
    component_id: str | None = Field(default=None, max_length=64)
    correctable: bool
    message: str = Field(min_length=1, max_length=512)


class PlanValidationReport(BaseModel):
    """Deterministic A2.3 validation outcome for one ExperimentPlan."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    plan_id: PlanId
    plan_version: int = Field(ge=1)
    valid: bool
    correctable: bool
    issues: tuple[PlanValidationIssue, ...] = ()
    warnings: tuple[str, ...] = ()
    checked_at: UtcDatetime = Field(default_factory=utc_now)


class RejectedPlanRecord(BaseModel):
    """Traceable record of a plan rejected during generation or bounded correction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    plan_id: PlanId
    plan_version: int = Field(ge=1)
    parent_plan_id: PlanId | None = None
    attempts_made: int = Field(ge=1)
    correctable: bool
    issues: tuple[PlanValidationIssue, ...] = ()
    validation_history: tuple[PlanValidationReport, ...] = ()
    reason: str = Field(min_length=1, max_length=512)
    error: ErrorInfo


class PlanConstraints(BaseModel):
    """Optional user or A4 replacement constraints applied during plan validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    allowed_estimators: tuple[str, ...] = ()
    forbidden_estimators: tuple[str, ...] = ()
    preferred_metric: str | None = Field(default=None, max_length=64)
    max_trials_per_candidate: int | None = Field(default=None, ge=1, le=200)
    prefer_lightweight: bool = False


class PlanGenerationRequest(BaseModel):
    """A1-authorized request dispatching A2 plan generation (Option A)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: RunId
    task_id: TaskId | None = None
    request_id: RequestId
    correlation_id: CorrelationId
    authorized_allowance: int = Field(ge=1, le=16)
    a1_approval_id: str = Field(min_length=3, max_length=128)
    budget_reference: BudgetReference | None = None
    constraints: PlanConstraints = Field(default_factory=PlanConstraints)
    is_top_up: bool = False
    existing_model_families: tuple[str, ...] = ()
    random_seed: int = Field(default=42, ge=0, le=2**31 - 1)


class PlanGenerationHandoff(BaseModel):
    """A2->A3 handoff containing only deterministically valid plans + rejection diagnostics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="a2.plan_handoff", producer="A2")
    )
    run_id: RunId
    correlation_id: CorrelationId
    request_id: RequestId
    a1_approval_id: str = Field(min_length=3, max_length=128)
    authorized_allowance: int = Field(ge=1)
    valid_plans: tuple[ExperimentPlan, ...] = ()
    rejected_plans: tuple[RejectedPlanRecord, ...] = ()
    validation_reports: tuple[PlanValidationReport, ...] = ()
    llm_calls_used: int = Field(default=0, ge=0)
    tokens_used: int = Field(default=0, ge=0)
    created_at: UtcDatetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _validate_handoff_bounds(self) -> PlanGenerationHandoff:
        if len(self.valid_plans) > self.authorized_allowance:
            raise ValueError("valid_plans count cannot exceed A1 authorized_allowance")
        return self
