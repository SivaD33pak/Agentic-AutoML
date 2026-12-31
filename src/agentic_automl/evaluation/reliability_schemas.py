"""M4 Typed contracts for two-stage reliability assessment and SHAP explainability."""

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
    RunId,
    UtcDatetime,
    utc_now,
)
from agentic_automl.pipelines import PipelineTaskType


class ReliabilityErrorCode(StrEnum):
    """Normalized M4 error codes mapped onto F3 ErrorInfo."""

    FINAL_TEST_ACCESS_FORBIDDEN = "M4.FINAL_TEST_ACCESS_FORBIDDEN"
    INVALID_CONTEXT = "M4.INVALID_CONTEXT"
    UNSUPPORTED_ASSESSMENT = "M4.UNSUPPORTED_ASSESSMENT"
    BUDGET_EXCEEDED = "M4.BUDGET_EXCEEDED"
    ASSESSMENT_FAILED = "M4.ASSESSMENT_FAILED"


class ReliabilityError(Exception):
    """Domain exception raised by M4 carrying a privacy-safe F3 ErrorInfo."""

    def __init__(self, error_info: ErrorInfo) -> None:
        super().__init__(error_info.message)
        self.error_info = error_info


def make_reliability_error(
    code: ReliabilityErrorCode,
    message: str,
    *,
    category: ErrorCategory,
    severity: ErrorSeverity = ErrorSeverity.ERROR,
    retryable: bool = False,
    details: Mapping[str, Any] | None = None,
    cause: ErrorInfo | None = None,
) -> ErrorInfo:
    """Construct a privacy-safe F3 ErrorInfo envelope owned by M4."""
    return ErrorInfo(
        metadata=ContractMetadata(schema_name="f3.error_info", producer="M4"),
        code=code.value,
        category=category,
        severity=severity,
        message=message,
        retryable=retryable,
        details=dict(details) if details is not None else {},
        producer="M4",
        cause=cause,
    )


class AssessmentStage(StrEnum):
    """Approved two-stage M3-M4 sequencing."""

    PRE_SELECTION = "pre_selection"
    POST_SELECTION = "post_selection"


class PartitionKind(StrEnum):
    """Identifies dataset partition supplied to M4 (FINAL_TEST is strictly forbidden)."""

    DEVELOPMENT_TRAIN = "development_train"
    DEVELOPMENT_VALIDATION = "development_validation"
    FINAL_TEST = "final_test"


class DiagnosticStatus(StrEnum):
    """Explicit M4 status separating pass/warning/fail from unsupported/inconclusive."""

    PASSED = "passed"
    WARNING = "warning"
    FAILED = "failed"
    UNSUPPORTED = "unsupported"
    INCONCLUSIVE = "inconclusive"


class PerturbationSpec(BaseModel):
    """Definition of one controlled robustness perturbation test."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str = Field(pattern=r"^(missing_values|gaussian_noise)$")
    magnitude: float = Field(gt=0.0, le=1.0)
    target_columns: tuple[str, ...] = ()
    sample_rows: int = Field(ge=1)
    random_seed: int = Field(ge=0, le=2**31 - 1)


class PerturbationOutcome(BaseModel):
    """Measured sensitivity & degradation for one perturbation condition."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    spec: PerturbationSpec
    status: DiagnosticStatus
    baseline_score: float | None = None
    perturbed_score: float | None = None
    metric_degradation: float | None = None
    prediction_flip_rate: float | None = None
    normalized_shift: float | None = None
    notes: str = Field(default="", max_length=512)


class RobustnessReport(BaseModel):
    """M4.1 Controlled missing-value and scale-aware noise robustness report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: DiagnosticStatus
    sample_rows: int = Field(ge=0)
    source_data_unmodified: bool = True
    pipeline_unmodified: bool = True
    outcomes: tuple[PerturbationOutcome, ...] = ()
    max_metric_degradation: float | None = None
    warnings: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


class StabilityReport(BaseModel):
    """M4.2 Prediction repeatability and bootstrap metric stability summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: DiagnosticStatus
    repeatability_exact_match_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    bootstrap_resamples: int = Field(default=0, ge=0)
    bootstrap_metric_mean: float | None = None
    bootstrap_metric_std: float | None = Field(default=None, ge=0.0)
    bootstrap_ci_low: float | None = None
    bootstrap_ci_high: float | None = None
    sample_rows: int = Field(default=0, ge=0)
    random_seed: int = Field(ge=0, le=2**31 - 1)
    warnings: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


class CalibrationBin(BaseModel):
    """Single bin of a reliability diagram."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bin_index: int = Field(ge=0)
    bin_lower: float = Field(ge=0.0, le=1.0)
    bin_upper: float = Field(ge=0.0, le=1.0)
    count: int = Field(ge=0)
    mean_confidence: float | None = None
    empirical_accuracy: float | None = None


class CalibrationReport(BaseModel):
    """M4.2 Calibration diagnostics (Brier score, ECE, reliability diagram)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: DiagnosticStatus
    applicable: bool
    n_bins: int = Field(default=10, ge=2)
    brier_score: float | None = Field(default=None, ge=0.0)
    expected_calibration_error: float | None = Field(default=None, ge=0.0, le=1.0)
    bins: tuple[CalibrationBin, ...] = ()
    sample_rows: int = Field(default=0, ge=0)
    reason: str | None = Field(default=None, max_length=512)
    warnings: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


class PerClassMetric(BaseModel):
    """Per-class precision/recall/F1/support summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    class_label: str = Field(min_length=1, max_length=128)
    support: int = Field(ge=0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)


class ClassDiagnosticsReport(BaseModel):
    """M4.3 Class-imbalance and per-class diagnostics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: DiagnosticStatus
    applicable: bool
    class_counts: dict[str, int] = Field(default_factory=dict)
    imbalance_ratio: float | None = Field(default=None, ge=1.0)
    per_class_metrics: tuple[PerClassMetric, ...] = ()
    warnings: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


class FeatureAttribution(BaseModel):
    """Global or local feature attribution entry (privacy-sanitized)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    feature_name: str = Field(min_length=1, max_length=256)
    importance_or_value: float
    display_value: str | None = Field(default=None, max_length=128)


class LocalExplanation(BaseModel):
    """Bounded per-sample SHAP explanation without raw sensitive values."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_index: int = Field(ge=0)
    base_value: float | None = None
    prediction: Any = None
    top_contributions: tuple[FeatureAttribution, ...] = ()


class ShapExplanationReport(BaseModel):
    """M4.3 Global and local SHAP explanation report with strict non-causal caveats."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: DiagnosticStatus
    applicable: bool
    explainer_type: str | None = Field(default=None, max_length=64)
    background_sample_count: int = Field(default=0, ge=0)
    explained_sample_count: int = Field(default=0, ge=0)
    global_importance: tuple[FeatureAttribution, ...] = ()
    local_explanations: tuple[LocalExplanation, ...] = ()
    sensitive_columns_redacted: int = Field(default=0, ge=0)
    random_seed: int = Field(ge=0, le=2**31 - 1)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    caveat: str = Field(
        default=(
            "SHAP describes model behaviour under tested conditions; it is not proof of "
            "causality, fairness certification, or universal reliability."
        ),
        min_length=1,
        max_length=512,
    )
    warnings: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


class ReliabilityAssessmentConfig(BaseModel):
    """Configuration controlling one M4 assessment execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stage: AssessmentStage
    partition_kind: PartitionKind = PartitionKind.DEVELOPMENT_VALIDATION
    policy_triggered: bool = True
    selection_record_id: str | None = Field(default=None, max_length=128)
    selected_candidate_id: CandidateId | None = None
    run_robustness: bool = True
    run_stability: bool = True
    run_calibration: bool = True
    run_class_diagnostics: bool = True
    run_shap: bool = False
    max_perturbation_rows: int = Field(default=500, ge=10, le=10_000)
    max_shap_background_samples: int = Field(default=50, ge=5, le=500)
    max_shap_explain_samples: int = Field(default=50, ge=5, le=500)
    calibration_n_bins: int = Field(default=10, ge=2, le=50)
    random_seed: int = Field(default=42, ge=0, le=2**31 - 1)
    sensitive_columns: tuple[str, ...] = ()
    column_aliases: dict[str, str] = Field(default_factory=dict)


class ReliabilityAssessmentResult(BaseModel):
    """F3-composed two-stage M4 reliability & explainability result."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="m4.reliability_result", producer="M4")
    )
    assessment_id: str = Field(min_length=3, max_length=128)
    run_id: RunId
    candidate_id: CandidateId
    correlation_id: CorrelationId
    dataset_reference: DatasetReference
    pipeline_config_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    task_type: PipelineTaskType
    primary_metric: str = Field(min_length=1, max_length=64)
    stage: AssessmentStage
    partition_used: PartitionKind
    selection_record_id: str | None = None
    overall_status: DiagnosticStatus
    can_select_candidate: bool = False
    reopens_selection: bool = False
    robustness: RobustnessReport | None = None
    stability: StabilityReport | None = None
    calibration: CalibrationReport | None = None
    class_diagnostics: ClassDiagnosticsReport | None = None
    shap_explanations: ShapExplanationReport | None = None
    caveats: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    duration_seconds: float = Field(default=0.0, ge=0.0)
    error: ErrorInfo | None = None
    created_at: UtcDatetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _enforce_m4_invariants(self) -> ReliabilityAssessmentResult:
        if self.metadata.schema_name != "m4.reliability_result":
            raise ValueError(
                "ReliabilityAssessmentResult metadata.schema_name must be 'm4.reliability_result'"
            )
        if self.partition_used == PartitionKind.FINAL_TEST:
            raise ValueError("M4 must never operate on FINAL_TEST partition")
        if self.can_select_candidate or self.reopens_selection:
            raise ValueError(
                "M4 cannot hold candidate selection authority or reopen M3 selection"
            )
        return self
