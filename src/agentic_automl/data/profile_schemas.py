"""F3-composed typed schemas, settings, and error helpers for D2 Dataset Profiling."""

from __future__ import annotations

import math
from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import SettingsConfigDict

from agentic_automl.config import DomainSettingsBase
from agentic_automl.contracts import (
    ContractMetadata,
    DatasetReference,
    ErrorCategory,
    ErrorInfo,
    ErrorSeverity,
    UtcDatetime,
    utc_now,
)


def _finite_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    val = float(value)
    if not math.isfinite(val):
        return None
    return val


FiniteFloatOpt = Annotated[float | None, AfterValidator(_finite_float_or_none)]


class D2ProfilingSettings(DomainSettingsBase):
    """Typed D2 deterministic profiling, hybrid sampling, and resource thresholds."""

    model_config = SettingsConfigDict(
        env_prefix="AGENTIC_AUTOML_PROFILING_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
        validate_default=True,
        frozen=True,
    )

    profiler_version: str = Field(default="d2-1.0", min_length=1, max_length=32)
    sampling_row_threshold: int = Field(default=10_000, ge=10, le=10_000_000)
    sample_size: int = Field(default=5_000, ge=5, le=1_000_000)
    sampling_seed: int = Field(default=42, ge=0, le=2**31 - 1)
    max_exact_duplicate_rows: int = Field(default=100_000, ge=1, le=10_000_000)
    max_exact_duplicate_cells: int = Field(default=5_000_000, ge=1, le=500_000_000)
    max_columns_to_profile: int = Field(default=1_000, ge=1, le=50_000)
    max_top_categories: int = Field(default=10, ge=1, le=100)
    high_cardinality_threshold: int = Field(default=50, ge=2, le=100_000)
    high_cardinality_ratio: float = Field(default=0.5, gt=0.0, le=1.0)
    near_constant_dominant_ratio: float = Field(default=0.98, gt=0.5, le=1.0)
    high_missingness_ratio: float = Field(default=0.30, gt=0.0, le=1.0)
    iqr_multiplier: float = Field(default=1.5, gt=0.0, le=10.0)
    rare_class_min_count: int = Field(default=5, ge=1, le=10_000)
    rare_class_min_ratio: float = Field(default=0.02, gt=0.0, lt=0.5)
    imbalance_ratio_threshold: float = Field(default=5.0, gt=1.0, le=10_000.0)
    leakage_correlation_threshold: float = Field(default=0.95, gt=0.0, le=1.0)
    leakage_exact_match_threshold: float = Field(default=0.98, gt=0.0, le=1.0)
    redundant_feature_correlation_threshold: float = Field(default=0.98, gt=0.0, le=1.0)
    max_profiling_seconds: float = Field(default=30.0, gt=0.0, le=3600.0)
    missing_value_tokens: tuple[str, ...] = (
        "",
        "NA",
        "N/A",
        "na",
        "n/a",
        "null",
        "NULL",
        "None",
        "none",
        "NaN",
        "nan",
        "?",
    )


class AccuracyLabel(StrEnum):
    """Per-result accuracy & completeness semantics required by D2 & D3."""

    EXACT = "exact"
    ESTIMATED = "estimated"
    UNAVAILABLE = "unavailable"
    INCOMPLETE = "incomplete"


class LogicalColumnType(StrEnum):
    """Deterministic physical/logical column type indicators."""

    INTEGER = "integer"
    FLOAT = "float"
    BOOLEAN = "boolean"
    CATEGORICAL = "categorical"
    DATE_LIKE = "date_like"
    TEXT_LIKE = "text_like"
    EMPTY = "empty"
    UNKNOWN = "unknown"


class ProfilingStatus(StrEnum):
    """Overall D2 profiling execution status distinct from dataset quality findings."""

    COMPLETE = "complete"
    PARTIAL = "partial"
    FAILED = "failed"


class WarningSeverity(StrEnum):
    """Severity level for structured D2 dataset quality/integrity warnings."""

    INFO = "info"
    WARNING = "warning"
    HIGH = "high"


class SamplingStrategy(StrEnum):
    """Sampling method recorded for hybrid profiling."""

    FULL_DATA = "full_data"
    SIMPLE_RANDOM = "simple_random"


class ProfileWarningCode(StrEnum):
    """Structured warning codes emitted by D2."""

    EMPTY_COLUMN = "D2.WARN.EMPTY_COLUMN"
    CONSTANT_COLUMN = "D2.WARN.CONSTANT_COLUMN"
    NEAR_CONSTANT_COLUMN = "D2.WARN.NEAR_CONSTANT_COLUMN"
    HIGH_MISSINGNESS = "D2.WARN.HIGH_MISSINGNESS"
    DUPLICATE_ROWS = "D2.WARN.DUPLICATE_ROWS"
    DUPLICATE_COLUMN_NAMES = "D2.WARN.DUPLICATE_COLUMN_NAMES"
    HIGH_CARDINALITY = "D2.WARN.HIGH_CARDINALITY"
    POTENTIAL_IDENTIFIER = "D2.WARN.POTENTIAL_IDENTIFIER"
    INCONSISTENT_TYPES = "D2.WARN.INCONSISTENT_TYPES"
    REDUNDANT_FEATURES = "D2.WARN.REDUNDANT_FEATURES"
    OUTLIERS_DETECTED = "D2.WARN.OUTLIERS_DETECTED"
    CLASS_IMBALANCE = "D2.WARN.CLASS_IMBALANCE"
    RARE_CLASSES = "D2.WARN.RARE_CLASSES"
    TARGET_MISSINGNESS = "D2.WARN.TARGET_MISSINGNESS"
    POTENTIAL_LEAKAGE = "D2.WARN.POTENTIAL_LEAKAGE"
    SAMPLING_APPLIED = "D2.WARN.SAMPLING_APPLIED"
    INCOMPLETE_CHECK = "D2.WARN.INCOMPLETE_CHECK"


class ProfilingErrorCode(StrEnum):
    """Normalized D2 error codes mapped onto F3 ErrorInfo."""

    INVALID_TARGET = "D2.INVALID_TARGET"
    DATASET_LOAD_FAILED = "D2.DATASET_LOAD_FAILED"
    LIMIT_EXCEEDED = "D2.LIMIT_EXCEEDED"
    VERSION_MISMATCH = "D2.VERSION_MISMATCH"


def make_profiling_error(
    code: ProfilingErrorCode,
    message: str,
    *,
    category: ErrorCategory,
    severity: ErrorSeverity = ErrorSeverity.ERROR,
    retryable: bool = False,
    details: Mapping[str, Any] | None = None,
    cause: ErrorInfo | None = None,
) -> ErrorInfo:
    """Construct a privacy-safe F3 ErrorInfo envelope owned by D2."""
    return ErrorInfo(
        metadata=ContractMetadata(schema_name="f3.error_info", producer="D2"),
        code=code.value,
        category=category,
        severity=severity,
        message=message,
        retryable=retryable,
        details=dict(details) if details is not None else {},
        producer="D2",
        cause=cause,
    )


class SamplingParameters(BaseModel):
    """Deterministic sampling metadata recorded whenever Estimated results are produced."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    strategy: SamplingStrategy
    sample_size: int = Field(ge=1)
    population_size: int = Field(ge=1)
    random_seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    fraction: float = Field(gt=0.0, le=1.0)


class AccuracyResultMetadata(BaseModel):
    """Accuracy/completeness label and method metadata per profiling check/section."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: AccuracyLabel
    method: str = Field(min_length=1, max_length=128)
    sampling: SamplingParameters | None = None
    reason: str | None = Field(default=None, max_length=512)

    @model_validator(mode="after")
    def _validate_accuracy_invariants(self) -> AccuracyResultMetadata:
        if self.label == AccuracyLabel.ESTIMATED:
            if self.sampling is None:
                raise ValueError("ESTIMATED accuracy metadata requires sampling parameters")
            if self.sampling.strategy == SamplingStrategy.FULL_DATA:
                raise ValueError("ESTIMATED accuracy metadata cannot claim FULL_DATA strategy")
        elif self.label == AccuracyLabel.EXACT:
            if self.sampling is not None:
                raise ValueError("EXACT accuracy metadata must not include sampling parameters")
        elif self.label == AccuracyLabel.INCOMPLETE and (
            not self.reason or not self.reason.strip()
        ):
            raise ValueError("INCOMPLETE accuracy metadata requires an explicit reason")
        return self


class ColumnSchemaInfo(BaseModel):
    """Deterministic schema and structural profile for one dataset column (D2.1)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    column_name: str = Field(min_length=1, max_length=256)
    position: int = Field(ge=0)
    physical_dtype: str = Field(min_length=1, max_length=64)
    logical_type: LogicalColumnType
    type_evidence: str = Field(min_length=1, max_length=256)
    non_missing_count: int = Field(ge=0)
    missing_count: int = Field(ge=0)
    unique_count: int = Field(ge=0)
    cardinality_ratio: float = Field(ge=0.0, le=1.0)
    is_empty: bool = False
    is_constant: bool = False
    is_near_constant: bool = False
    dominant_ratio: FiniteFloatOpt = None
    is_high_cardinality: bool = False
    is_potential_identifier: bool = False
    inconsistent_type_count: int = Field(default=0, ge=0)
    memory_bytes: int = Field(default=0, ge=0)
    accuracy: AccuracyResultMetadata


class MissingnessColumnInfo(BaseModel):
    """Exact/bounded missingness breakdown for one column (D2.2)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    column_name: str = Field(min_length=1, max_length=256)
    missing_count: int = Field(ge=0)
    non_missing_count: int = Field(ge=0)
    missing_pct: float = Field(ge=0.0, le=100.0)
    is_fully_empty: bool = False
    is_high_missingness: bool = False


class MissingnessSummary(BaseModel):
    """Dataset-wide missingness summary (D2.2)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_cells: int = Field(ge=0)
    total_missing_cells: int = Field(ge=0)
    overall_missing_pct: float = Field(ge=0.0, le=100.0)
    rows_with_any_missing: int = Field(ge=0)
    rows_with_any_missing_pct: float = Field(ge=0.0, le=100.0)
    fully_empty_columns: tuple[str, ...] = ()
    high_missingness_columns: tuple[str, ...] = ()
    co_missing_column_groups: tuple[tuple[str, ...], ...] = ()
    columns: tuple[MissingnessColumnInfo, ...] = ()
    accuracy: AccuracyResultMetadata


class DuplicateIntegritySummary(BaseModel):
    """Duplicate rows, duplicate columns, and redundant feature indicators (D2.2)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exact_duplicate_row_count: int | None = Field(default=None, ge=0)
    exact_duplicate_row_pct: FiniteFloatOpt = None
    duplicate_rows_accuracy: AccuracyResultMetadata
    duplicate_column_names: tuple[str, ...] = ()
    redundant_feature_pairs: tuple[tuple[str, str, float], ...] = ()
    redundant_features_accuracy: AccuracyResultMetadata


class OutlierIndicator(BaseModel):
    """Deterministic IQR outlier indicator without automatic row removal (D2.3)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: str = Field(min_length=1, max_length=64)
    multiplier: float = Field(gt=0.0)
    lower_fence: FiniteFloatOpt = None
    upper_fence: FiniteFloatOpt = None
    outlier_count: int = Field(ge=0)
    outlier_pct: float = Field(ge=0.0, le=100.0)


class NumericSummary(BaseModel):
    """Statistical summary for one numeric column (D2.3)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    column_name: str = Field(min_length=1, max_length=256)
    count: int = Field(ge=0)
    mean: FiniteFloatOpt = None
    std: FiniteFloatOpt = None
    min_value: FiniteFloatOpt = None
    q25: FiniteFloatOpt = None
    median: FiniteFloatOpt = None
    q75: FiniteFloatOpt = None
    max_value: FiniteFloatOpt = None
    skewness: FiniteFloatOpt = None
    outlier_indicator: OutlierIndicator | None = None
    accuracy: AccuracyResultMetadata


class CategoryFrequency(BaseModel):
    """Bounded category frequency entry (never emitted for high-cardinality/ID columns)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: str = Field(max_length=128)
    count: int = Field(ge=1)
    ratio: float = Field(gt=0.0, le=1.0)


class CategoricalSummary(BaseModel):
    """Bounded categorical/boolean/text distribution summary (D2.3)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    column_name: str = Field(min_length=1, max_length=256)
    count: int = Field(ge=0)
    unique_count: int = Field(ge=0)
    cardinality_ratio: float = Field(ge=0.0, le=1.0)
    is_high_cardinality: bool = False
    rare_category_count: int = Field(default=0, ge=0)
    top_categories: tuple[CategoryFrequency, ...] = ()
    top_categories_suppressed: bool = False
    suppression_reason: str | None = Field(default=None, max_length=256)
    avg_string_length: FiniteFloatOpt = None
    max_string_length: int | None = Field(default=None, ge=0)
    accuracy: AccuracyResultMetadata


class TargetProfile(BaseModel):
    """Profile of the D1-confirmed target column only (D2.4)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_column: str = Field(min_length=1, max_length=256)
    logical_type: LogicalColumnType
    non_missing_count: int = Field(ge=0)
    missing_count: int = Field(ge=0)
    missing_pct: float = Field(ge=0.0, le=100.0)
    unique_count: int = Field(ge=0)
    class_counts: Mapping[str, int] = Field(default_factory=dict)
    class_ratios: Mapping[str, float] = Field(default_factory=dict)
    rare_classes: tuple[str, ...] = ()
    imbalance_ratio: FiniteFloatOpt = None
    is_imbalanced: bool = False
    numeric_summary: NumericSummary | None = None
    numeric_validity_ratio: FiniteFloatOpt = None
    accuracy: AccuracyResultMetadata


class LeakageIndicator(BaseModel):
    """Warning-only indicator of potential target leakage or suspicious features (D2.4)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    column_name: str = Field(min_length=1, max_length=256)
    indicator_kind: str = Field(min_length=1, max_length=64)
    signal_strength: FiniteFloatOpt = None
    evidence: str = Field(min_length=1, max_length=512)
    caveat: str = Field(
        default="Heuristic warning only; not proof of data leakage.",
        min_length=1,
        max_length=256,
    )


class ProfileWarning(BaseModel):
    """Structured dataset-quality or resource-limitation warning emitted by D2."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: ProfileWarningCode
    severity: WarningSeverity
    message: str = Field(min_length=1, max_length=512)
    affected_columns: tuple[str, ...] = ()
    accuracy_label: AccuracyLabel | None = None


class DatasetProfile(BaseModel):
    """F3-composed, version-linked Dataset Profile owned by D2 (D2.5)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="d2.dataset_profile", producer="D2")
    )
    profile_id: str = Field(min_length=3, max_length=128)
    dataset_reference: DatasetReference
    confirmed_target_column: str = Field(min_length=1, max_length=256)
    row_count: int = Field(ge=1)
    column_count: int = Field(ge=1)
    memory_footprint_bytes: int = Field(ge=0)
    profiler_version: str = Field(min_length=1, max_length=32)
    profiled_at: UtcDatetime = Field(default_factory=utc_now)
    status: ProfilingStatus
    schema_accuracy: AccuracyResultMetadata
    distributions_accuracy: AccuracyResultMetadata
    target_accuracy: AccuracyResultMetadata
    sampling_parameters: SamplingParameters | None = None
    columns: tuple[ColumnSchemaInfo, ...] = Field(min_length=1)
    missingness: MissingnessSummary
    duplicates: DuplicateIntegritySummary
    numeric_summaries: tuple[NumericSummary, ...] = ()
    categorical_summaries: tuple[CategoricalSummary, ...] = ()
    target_profile: TargetProfile | None = None
    leakage_indicators: tuple[LeakageIndicator, ...] = ()
    warnings: tuple[ProfileWarning, ...] = ()
    limitations: tuple[str, ...] = ()
    error: ErrorInfo | None = None

    @model_validator(mode="after")
    def _validate_profile_invariants(self) -> DatasetProfile:
        if self.metadata.schema_name != "d2.dataset_profile":
            raise ValueError("DatasetProfile metadata.schema_name must be 'd2.dataset_profile'")
        col_names = {c.column_name for c in self.columns}
        if self.confirmed_target_column not in col_names:
            raise ValueError("confirmed_target_column must exist in profiled columns")
        if self.target_profile is not None and (
            self.target_profile.target_column != self.confirmed_target_column
        ):
            raise ValueError("target_profile.target_column must match confirmed_target_column")
        if (
            self.distributions_accuracy.label == AccuracyLabel.ESTIMATED
            and self.sampling_parameters is None
        ):
            raise ValueError(
                "sampling_parameters must be populated when distributions_accuracy is ESTIMATED"
            )
        return self
