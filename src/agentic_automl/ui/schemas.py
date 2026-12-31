"""S1 & S2 Typed presentation view-models consuming F3/D1/A1/M1–M5/E1/S3 contracts."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agentic_automl.artifacts import ArtifactLifecycleState
from agentic_automl.contracts import UtcDatetime, utc_now


class ErrorViewModel(BaseModel):
    """Privacy-safe structured error presentation model (no stack traces or host paths)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str
    category: str
    severity: str
    message: str
    retryable: bool = False
    recovery_guidance: str


# ---------------------------------------------------------------------------
# S1 — Workspace, Run Monitoring, Cancellation & History View-Models
# ---------------------------------------------------------------------------


class TaskSubmissionDraft(BaseModel):
    """User-entered draft forwarded to D1 contracts for authoritative validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_id: str
    version_id: str
    objective_original: str
    target_column: str
    target_confirmed_by_user: bool = True
    task_hint_override: str | None = None
    metric_preference: str | None = None
    timeout_seconds: float | None = None
    max_candidates: int | None = None
    max_trials: int | None = None
    enable_hpo: bool = False
    run_final_test: bool = False
    package_final_artifact: bool = True
    disable_memory_influence: bool = False


class BudgetVisibilityView(BaseModel):
    """Configured A1 execution limits surfaced clearly in S1 workspace."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_timeout_seconds: float
    task_timeout_seconds: float
    max_candidates: int
    max_total_experiments: int
    max_llm_calls: int
    max_revisions: int
    cpu_limit: float
    memory_mb: int


class ValidationSummaryView(BaseModel):
    """D1 normalization result presented before submission without duplicating validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    valid: bool
    normalized_request: Any | None = None
    task_hint: str | None = None
    target_column: str | None = None
    dataset_id: str | None = None
    version_id: str | None = None
    row_count: int | None = None
    column_count: int | None = None
    warnings: tuple[str, ...] = ()
    error: ErrorViewModel | None = None
    privacy_notice: str = (
        "Local-only MVP: raw CSV rows, protected PII mappings, and secrets are never "
        "sent to external services or LLM prompts."
    )


class SubmissionReceipt(BaseModel):
    """Correlates S1 submission request/idempotency key to authoritative A1 run ID."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str
    run_id: str
    correlation_id: str
    idempotency_key: str
    deduplicated: bool = False
    initial_state: str
    submitted_at: UtcDatetime = Field(default_factory=utc_now)


class CandidateStatusView(BaseModel):
    """Per-candidate status view derived strictly from A1/M1 records."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: str
    estimator_id: str | None = None
    state: str
    primary_score: float | None = None
    error: ErrorViewModel | None = None


class RunEventView(BaseModel):
    """Authoritative F3/A1 event entry presented in timeline order."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_type: str
    category: str
    producer: str
    occurred_at: UtcDatetime
    summary: str


class RunStatusView(BaseModel):
    """Authoritative A1/E1 run status view (never infers progress when unavailable)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    correlation_id: str | None = None
    state: str
    state_version: int = Field(ge=0)
    is_terminal: bool
    progress_available: bool
    progress_message: str
    current_stage: str
    candidates: tuple[CandidateStatusView, ...] = ()
    events: tuple[RunEventView, ...] = ()
    warnings: tuple[str, ...] = ()
    error_view: ErrorViewModel | None = None
    cancellation_status: str = "not_requested"
    packaging_status: str | None = None
    packaging_error_view: ErrorViewModel | None = None
    artifact_id: str | None = None
    service_available: bool = True
    refreshed_at: UtcDatetime = Field(default_factory=utc_now)


class CancellationRequestStatus(StrEnum):
    """Distinguishes UI cancellation request from A1's authoritative outcome."""

    REQUESTED = "requested"
    ACCEPTED_PENDING = "accepted_pending"
    CONFIRMED_CANCELLED = "confirmed_cancelled"
    REJECTED_ALREADY_TERMINAL = "rejected_already_terminal"
    REJECTED_NOT_FOUND = "rejected_not_found"


class CancellationRequestResult(BaseModel):
    """Structured A1 cancellation request outcome returned to S1."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    status: CancellationRequestStatus
    authoritative_run_state: str | None = None
    idempotent_repeat: bool = False
    message: str


class RunNavigationTarget(BaseModel):
    """Stable identifier-based navigation references (never raw host paths)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    results_available: bool = False
    report_available: bool = False
    report_artifact_id: str | None = None
    artifact_available: bool = False
    artifact_id: str | None = None
    artifact_state: ArtifactLifecycleState | None = None


class HistoryRowView(BaseModel):
    """Single persisted E1 run-history row enriched with S3/M5 availability."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    task_type: str
    objective_sanitized: str
    lifecycle_status: str
    primary_metric: str | None = None
    validation_protocol: str | None = None
    dataset_id: str
    dataset_version: str
    dataset_reference_available: bool
    selected_candidate_id: str | None = None
    started_at: UtcDatetime
    finished_at: UtcDatetime | None = None
    navigation: RunNavigationTarget


class HistoryPageView(BaseModel):
    """Paginated E1-backed run history view."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rows: tuple[HistoryRowView, ...] = ()
    total_count: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
    has_more: bool = False
    service_available: bool = True
    error_view: ErrorViewModel | None = None


# ---------------------------------------------------------------------------
# S2 — Five Logical Results Dashboard View-Models
# ---------------------------------------------------------------------------


class ContextualMetricItem(BaseModel):
    """Metric value with full protocol, partition, and provenance context (no recomputation)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metric_name: str
    value: float | None = None
    formatted_value: str
    available: bool
    unavailable_reason: str | None = None
    direction: str | None = None
    unit: str = "score"
    task_type: str | None = None
    evaluation_protocol: str | None = None
    split_identity: str | None = None
    partition_label: str
    quality_flag: str | None = None
    source_run_id: str
    source_candidate_id: str | None = None


class RunSummarySectionView(BaseModel):
    """S2 Section 2.1 — Overall Run Summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    authoritative_state: str
    task_type: str | None = None
    objective_sanitized: str | None = None
    dataset_id: str | None = None
    dataset_version: str | None = None
    dataset_row_count: int | None = None
    dataset_column_count: int | None = None
    dataset_available: bool = True
    selected_candidate_id: str | None = None
    selected_estimator_id: str | None = None
    selection_outcome_status: str | None = None
    warnings: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    packaging_status: str | None = None
    packaging_error: ErrorViewModel | None = None
    artifact_id: str | None = None
    report_available: bool = False
    report_status: str | None = None


class ModelPerformanceSectionView(BaseModel):
    """S2 Section 2.2 — Model Performance (partition-separated, never recomputed)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_type: str | None = None
    primary_metric: str | None = None
    dev_validation_metrics: tuple[ContextualMetricItem, ...] = ()
    training_metrics: tuple[ContextualMetricItem, ...] = ()
    final_test_metrics: tuple[ContextualMetricItem, ...] = ()
    final_test_authorized: bool = False
    final_test_notice: str
    fold_chart_rows: tuple[dict[str, Any], ...] = ()
    per_class_rows: tuple[dict[str, Any], ...] = ()
    unsupported_visual_notices: tuple[str, ...] = ()


class ComparableCandidateRow(BaseModel):
    """Eligible, protocol-compatible candidate compared on development/validation only."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rank: int = Field(ge=1)
    candidate_id: str
    estimator_id: str
    primary_metric: str
    primary_score: float
    cv_std: float | None = None
    duration_seconds: float
    evaluation_protocol: str
    split_identity: str
    partition_label: str
    is_baseline: bool = False
    is_selected: bool = False
    tied_with_top: bool = False
    reliability_status: str | None = None


class IncomparableCandidateRow(BaseModel):
    """Segregated candidate excluded from primary comparison (incomplete or mismatched)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: str
    estimator_id: str | None = None
    status: str
    reasons: tuple[str, ...] = ()


class CandidateComparisonSectionView(BaseModel):
    """S2 Section 2.3 — Candidate Comparison & Authoritative M3 Selection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    selection_policy_summary: str | None = None
    selection_outcome_status: str | None = None
    selected_candidate_id: str | None = None
    selection_rationale: str | None = None
    tie_detected: bool = False
    tie_breaker_used: str | None = None
    comparable_candidates: tuple[ComparableCandidateRow, ...] = ()
    excluded_or_incomparable_candidates: tuple[IncomparableCandidateRow, ...] = ()
    final_test_winner_metrics: tuple[ContextualMetricItem, ...] = ()
    final_test_separation_notice: str = (
        "Candidate comparison uses development/validation evidence only. Final-test metrics "
        "are displayed separately solely for M3's selected model after authorized evaluation."
    )


class HPOTrialRow(BaseModel):
    """Single recorded M2/E1 trial row preserving mixed/incomplete statuses."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trial_number: int | None = None
    candidate_id: str
    experiment_id: str | None = None
    estimator_id: str
    status: str
    objective_value: float | None = None
    objective_display: str
    duration_seconds: float | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    is_baseline: bool = False


class HPOHistorySectionView(BaseModel):
    """S2 Section 2.4 — HPO Trials & Experiment History."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hpo_available: bool = False
    study_name: str | None = None
    estimator_id: str | None = None
    primary_metric: str | None = None
    direction: str | None = None
    sampler: str | None = None
    recorded_budget_summary: str | None = None
    status_counts: dict[str, int] = Field(default_factory=dict)
    trials_page: tuple[HPOTrialRow, ...] = ()
    total_trials: int = Field(default=0, ge=0)
    page_offset: int = Field(default=0, ge=0)
    page_limit: int = Field(default=50, ge=1)
    has_more: bool = False
    objective_trajectory_points: tuple[dict[str, Any], ...] = ()
    experiment_events: tuple[RunEventView, ...] = ()
    missing_data_notices: tuple[str, ...] = ()


class ReliabilityEvidenceCard(BaseModel):
    """Single M4 diagnostic/explanation card preserving stage, partition, and caveats."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    assessment_id: str
    candidate_id: str
    stage: str
    partition_used: str
    overall_status: str
    robustness_status: str | None = None
    max_metric_degradation: float | None = None
    stability_status: str | None = None
    bootstrap_metric_mean: float | None = None
    bootstrap_metric_std: float | None = None
    calibration_status: str | None = None
    brier_score: float | None = None
    ece: float | None = None
    shap_status: str | None = None
    shap_explainer_type: str | None = None
    caveats: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


class ReliabilityExplainabilitySectionView(BaseModel):
    """S2 Section 2.5 — Two-Stage M4 Reliability & Explainability."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pre_selection_evidence: tuple[ReliabilityEvidenceCard, ...] = ()
    post_selection_evidence: tuple[ReliabilityEvidenceCard, ...] = ()
    shap_global_features: tuple[dict[str, Any], ...] = ()
    shap_local_explanations: tuple[dict[str, Any], ...] = ()
    shap_caveat: str | None = None
    calibration_bins: tuple[dict[str, Any], ...] = ()
    perturbation_outcomes: tuple[dict[str, Any], ...] = ()
    limitations: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    availability_notices: tuple[str, ...] = ()


class ResultsDashboardView(BaseModel):
    """Complete S2 five-section results presentation view."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_summary: RunSummarySectionView
    model_performance: ModelPerformanceSectionView
    candidate_comparison: CandidateComparisonSectionView
    hpo_history: HPOHistorySectionView
    reliability_explainability: ReliabilityExplainabilitySectionView
    navigation: RunNavigationTarget
