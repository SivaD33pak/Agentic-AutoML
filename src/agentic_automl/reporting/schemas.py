"""M5 Typed contracts for evidence collection, provenance validation, and reports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentic_automl.contracts import (
    ArtifactReference,
    ContractMetadata,
    CorrelationId,
    ErrorCategory,
    ErrorInfo,
    ErrorSeverity,
    PrivacyDecisionReference,
    RunContext,
    RunId,
    UtcDatetime,
    utc_now,
)
from agentic_automl.data import DatasetProfile, TaskUnderstandingAssessment
from agentic_automl.evaluation import ReliabilityAssessmentResult, SelectionRecord
from agentic_automl.hpo import HPOSummaryResult
from agentic_automl.pipelines import PipelineSpecification
from agentic_automl.sandbox import SandboxExecutionResult
from agentic_automl.training import FinalTestEvaluationResult, TrainingResult


class ReportingErrorCode(StrEnum):
    """Normalized M5 error codes mapped onto F3 ErrorInfo."""

    MISSING_EVIDENCE = "M5.MISSING_EVIDENCE"
    INCONSISTENT_EVIDENCE = "M5.INCONSISTENT_EVIDENCE"
    PROVENANCE_MISMATCH = "M5.PROVENANCE_MISMATCH"
    NARRATIVE_UNGROUNDED = "M5.NARRATIVE_UNGROUNDED"
    RENDER_FAILED = "M5.RENDER_FAILED"
    PRIVACY_VIOLATION = "M5.PRIVACY_VIOLATION"


class ReportingError(Exception):
    """Domain exception raised by M5 carrying a privacy-safe F3 ErrorInfo."""

    def __init__(self, error_info: ErrorInfo) -> None:
        super().__init__(error_info.message)
        self.error_info = error_info


def make_reporting_error(
    code: ReportingErrorCode,
    message: str,
    *,
    category: ErrorCategory,
    severity: ErrorSeverity = ErrorSeverity.ERROR,
    retryable: bool = False,
    details: Mapping[str, Any] | None = None,
    cause: ErrorInfo | None = None,
) -> ErrorInfo:
    """Construct a privacy-safe F3 ErrorInfo envelope owned by M5."""
    return ErrorInfo(
        metadata=ContractMetadata(schema_name="f3.error_info", producer="M5"),
        code=code.value,
        category=category,
        severity=severity,
        message=message,
        retryable=retryable,
        details=dict(details) if details is not None else {},
        producer="M5",
        cause=cause,
    )


class ReportStatus(StrEnum):
    """Explicit M5 report completeness and consistency status."""

    COMPLETE = "complete"
    COMPLETE_WITH_WARNINGS = "complete_with_warnings"
    PARTIAL = "partial"
    INCONSISTENT = "inconsistent"


class EvidenceIssueSeverity(StrEnum):
    """Severity of missing, corrupt, conflicting, or incomplete evidence findings."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class EvidenceIssue(BaseModel):
    """Structured finding surfaced instead of inventing missing values."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str = Field(min_length=3, max_length=64)
    severity: EvidenceIssueSeverity
    source_domain: str = Field(min_length=2, max_length=32)
    message: str = Field(min_length=1, max_length=512)


class ReportSourceReference(BaseModel):
    """Traceable reference linking a report section back to an authoritative source."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_domain: str = Field(min_length=2, max_length=32)
    record_kind: str = Field(min_length=2, max_length=64)
    record_id: str = Field(min_length=1, max_length=128)
    schema_name: str | None = Field(default=None, max_length=64)
    config_hash: str | None = Field(default=None, max_length=64)


class ExternalHistorySource(Protocol):
    """Read-only E1/S2/S3 interface consumed by M5 without implementing E1 persistence."""

    def list_artifact_references(self, run_id: str) -> Sequence[ArtifactReference]: ...

    def get_run_metadata(self, run_id: str) -> Mapping[str, Any] | None: ...


class EvidenceBundle(BaseModel):
    """Normalized authoritative inputs collected across D1-D4, P1-P4, M1-M4, and E1/S2/S3."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: RunId
    correlation_id: CorrelationId
    run_context: RunContext | None = None
    workflow_status: str = Field(default="unknown", min_length=1, max_length=64)
    dataset_profile: DatasetProfile | None = None
    task_assessment: TaskUnderstandingAssessment | None = None
    privacy_decision: PrivacyDecisionReference | None = None
    pipeline_specs: tuple[PipelineSpecification, ...] = ()
    sandbox_results: tuple[SandboxExecutionResult, ...] = ()
    training_results: tuple[TrainingResult, ...] = ()
    hpo_summaries: tuple[HPOSummaryResult, ...] = ()
    selection_record: SelectionRecord | None = None
    final_test_result: FinalTestEvaluationResult | None = None
    reliability_results: tuple[ReliabilityAssessmentResult, ...] = ()
    artifact_references: tuple[ArtifactReference, ...] = ()
    external_run_metadata: dict[str, Any] = Field(default_factory=dict)
    issues: tuple[EvidenceIssue, ...] = ()
    source_references: tuple[ReportSourceReference, ...] = ()


class ConsistencyCheckResult(BaseModel):
    """Outcome of M5.2 provenance & cross-section consistency verification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    checks_run: tuple[str, ...] = ()
    issues: tuple[EvidenceIssue, ...] = ()


class GroundedNarrative(BaseModel):
    """Optional M5.4 LLM narrative grounded strictly in sanitized, validated evidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = False
    grounded: bool = False
    executive_summary_narrative: str = Field(default="", max_length=4000)
    key_findings: tuple[str, ...] = ()
    caveats_summary: tuple[str, ...] = ()
    provider_model: str | None = None
    privacy_decision_id: str | None = None
    warnings: tuple[str, ...] = ()


class ReportSectionPresence(BaseModel):
    """Tracks which of the 10 approved report sections contain authoritative evidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    executive_summary: bool = True
    dataset_and_task: bool = False
    experiment_overview: bool = False
    comparison_and_selection: bool = False
    hyperparameter_optimization: bool = False
    final_model_performance: bool = False
    reliability_and_explainability: bool = False
    limitations_and_warnings: bool = True
    reproducibility_and_provenance: bool = True
    artifacts_and_references: bool = True


class ExperimentReport(BaseModel):
    """F3-composed canonical 10-section M5 results report (HTML primary, JSON machine)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="m5.experiment_report", producer="M5")
    )
    report_id: str = Field(min_length=3, max_length=128)
    report_version: int = Field(default=1, ge=1)
    supersedes_report_id: str | None = Field(default=None, min_length=3, max_length=128)
    run_id: RunId
    correlation_id: CorrelationId
    schema_version: str = Field(default="m5-1.0", min_length=1, max_length=32)
    template_version: str = Field(default="html-1.0", min_length=1, max_length=32)
    report_status: ReportStatus
    generated_at: UtcDatetime = Field(default_factory=utc_now)
    sections_present: ReportSectionPresence = Field(default_factory=ReportSectionPresence)

    # 1. Executive Summary
    executive_summary: dict[str, Any] = Field(default_factory=dict)
    # 2. Dataset and Task
    dataset_and_task: dict[str, Any] | None = None
    # 3. Experiment Overview
    experiment_overview: dict[str, Any] | None = None
    # 4. Candidate Comparison and Selection Rationale
    comparison_and_selection: dict[str, Any] | None = None
    # 5. Hyperparameter Optimization
    hyperparameter_optimization: dict[str, Any] | None = None
    # 6. Final Model Performance (kept strictly separate from validation)
    final_test_evaluated: bool = False
    final_test_status_message: str = Field(min_length=1, max_length=512)
    final_model_performance: dict[str, Any] | None = None
    # 7. Reliability and Explainability
    reliability_and_explainability: dict[str, Any] | None = None
    # 8. Limitations, Warnings, and Incomplete Work
    limitations_and_warnings: dict[str, Any] = Field(default_factory=dict)
    # 9. Reproducibility and Provenance
    reproducibility_and_provenance: dict[str, Any] = Field(default_factory=dict)
    # 10. Artifacts and Experiment References
    source_references: tuple[ReportSourceReference, ...] = ()
    artifact_references: tuple[ArtifactReference, ...] = ()

    consistency_check: ConsistencyCheckResult
    narrative: GroundedNarrative | None = None

    @model_validator(mode="after")
    def _validate_report_invariants(self) -> ExperimentReport:
        if self.metadata.schema_name != "m5.experiment_report":
            raise ValueError(
                "ExperimentReport metadata.schema_name must be 'm5.experiment_report'"
            )
        return self


class RenderedReportOutput(BaseModel):
    """Complete M5 reporting deliverable pairing structured report with HTML/JSON."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    report: ExperimentReport
    html_content: str = Field(min_length=1)
    json_content: str = Field(min_length=2)
    html_artifact_ref: ArtifactReference | None = None
    json_artifact_ref: ArtifactReference | None = None
