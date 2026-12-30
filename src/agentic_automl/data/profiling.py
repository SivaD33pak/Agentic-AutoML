"""Deterministic read-only D2 Dataset Profiling & Integrity engine (XIV-21, XIV-29–XIV-33)."""

from __future__ import annotations

import csv
import io
import logging
import math
import re
import time
import uuid
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from agentic_automl.contracts import DatasetReference, ErrorCategory, utc_now
from agentic_automl.data.profile_schemas import (
    AccuracyLabel,
    AccuracyResultMetadata,
    CategoricalSummary,
    CategoryFrequency,
    ColumnSchemaInfo,
    D2ProfilingSettings,
    DatasetProfile,
    DuplicateIntegritySummary,
    LeakageIndicator,
    LogicalColumnType,
    MissingnessColumnInfo,
    MissingnessSummary,
    NumericSummary,
    OutlierIndicator,
    ProfileWarning,
    ProfileWarningCode,
    ProfilingErrorCode,
    ProfilingStatus,
    SamplingParameters,
    SamplingStrategy,
    TargetProfile,
    WarningSeverity,
    make_profiling_error,
)
from agentic_automl.data.repository import DatasetManager
from agentic_automl.data.schemas import (
    DataError,
    DatasetVersionRecord,
    ParsingMetadata,
    SupportedTaskHint,
)

_PROFILING_LOGGER = logging.getLogger("agentic_automl.data.profiling")

_BOOL_TRUE_TOKENS = frozenset({"true", "yes", "y", "t", "1"})
_BOOL_FALSE_TOKENS = frozenset({"false", "no", "n", "f", "0"})
_BOOL_STRICT_WORDS = frozenset({"true", "false", "yes", "no"})
_INT_RE = re.compile(r"^[+-]?[0-9]+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")
_DATE_RE = re.compile(
    r"^(?:"
    r"[0-9]{4}[-/][0-9]{1,2}[-/][0-9]{1,2}"
    r"(?:[T ][0-9]{2}:[0-9]{2}(?::[0-9]{2})?(?:Z|[+-][0-9]{2}:?[0-9]{2})?)?"
    r"|"
    r"[0-9]{1,2}[-/][0-9]{1,2}[-/][0-9]{2,4}"
    r")$"
)
_ID_COLUMN_RE = re.compile(
    r"(?:^|_)(?:id|uuid|guid|identifier|record_id|row_id|index|idx|key|pk)$",
    re.IGNORECASE,
)
_LEAKAGE_NAME_RE = re.compile(
    r"(?:^|_)(?:target|label|outcome|leak|post_outcome|future|ground_truth|y_true)(?:$|_)",
    re.IGNORECASE,
)


def _new_profile_id() -> str:
    return f"prof_{uuid.uuid4().hex[:12]}"


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _detect_raw_duplicate_headers(
    raw_text: str,
    parsing: ParsingMetadata,
) -> tuple[str, ...]:
    if not parsing.has_header:
        return ()
    first_line = raw_text.splitlines()[0] if raw_text else ""
    if not first_line:
        return ()
    try:
        parsed_headers = next(csv.reader(io.StringIO(first_line), delimiter=parsing.delimiter))
    except csv.Error:
        return ()
    counts = Counter(col.strip() for col in parsed_headers)
    return tuple(sorted(name for name, count in counts.items() if name and count > 1))


def _infer_column_type(
    non_missing_values: list[str],
    *,
    total_rows: int,
    column_name: str,
    settings: D2ProfilingSettings,
) -> tuple[LogicalColumnType, str, int, int, bool, bool, float | None, bool, bool]:
    """Infer deterministic logical type and structural indicators without mutating data."""
    non_missing_count = len(non_missing_values)
    if non_missing_count == 0:
        return (
            LogicalColumnType.EMPTY,
            "All values in column are missing",
            0,
            0,
            True,
            True,
            None,
            False,
            False,
        )

    counts = Counter(non_missing_values)
    unique_count = len(counts)
    dominant_count = counts.most_common(1)[0][1]
    dominant_ratio = dominant_count / non_missing_count
    is_constant = unique_count == 1
    is_near_constant = (not is_constant) and dominant_ratio >= settings.near_constant_dominant_ratio

    lowered = [v.lower() for v in non_missing_values]
    int_matches = sum(1 for v in non_missing_values if _INT_RE.fullmatch(v))
    float_matches = sum(1 for v in non_missing_values if _FLOAT_RE.fullmatch(v))
    bool_word_matches = sum(1 for v in lowered if v in _BOOL_STRICT_WORDS)
    bool_any_matches = sum(
        1 for v in lowered if v in _BOOL_TRUE_TOKENS or v in _BOOL_FALSE_TOKENS
    )
    date_matches = sum(1 for v in non_missing_values if _DATE_RE.fullmatch(v))

    inconsistent_count = 0
    if bool_word_matches == non_missing_count and unique_count <= 2:
        logical_type = LogicalColumnType.BOOLEAN
        evidence = "All non-missing values match boolean tokens"
    elif int_matches == non_missing_count:
        logical_type = LogicalColumnType.INTEGER
        unique_set = set(non_missing_values)
        if unique_set.issubset({"0", "1"}):
            evidence = "Stored as integer 0/1 (could represent binary flag or numeric)"
        else:
            evidence = "All non-missing values match integer representation"
    elif float_matches == non_missing_count:
        logical_type = LogicalColumnType.FLOAT
        evidence = "All non-missing values parse as finite decimal/scientific numbers"
    elif date_matches == non_missing_count:
        logical_type = LogicalColumnType.DATE_LIKE
        evidence = "All non-missing values match ISO/calendar date-like formats"
    elif float_matches >= 0.8 * non_missing_count and float_matches < non_missing_count:
        logical_type = LogicalColumnType.FLOAT
        inconsistent_count = non_missing_count - float_matches
        evidence = (
            f"Predominantly numeric ({float_matches}/{non_missing_count}); "
            f"{inconsistent_count} non-numeric entries"
        )
    elif bool_any_matches == non_missing_count and unique_count <= 2:
        logical_type = LogicalColumnType.BOOLEAN
        evidence = "Binary two-state indicator tokens"
    elif date_matches >= 0.8 * non_missing_count and date_matches < non_missing_count:
        logical_type = LogicalColumnType.DATE_LIKE
        inconsistent_count = non_missing_count - date_matches
        evidence = f"Predominantly date-like with {inconsistent_count} inconsistent entries"
    else:
        avg_len = sum(len(v) for v in non_missing_values) / non_missing_count
        has_spaces = sum(1 for v in non_missing_values if " " in v) / non_missing_count
        if avg_len >= 32.0 or (has_spaces >= 0.5 and unique_count / non_missing_count >= 0.7):
            logical_type = LogicalColumnType.TEXT_LIKE
            evidence = f"Free-text indicator (avg_len={avg_len:.1f}, unique={unique_count})"
        else:
            logical_type = LogicalColumnType.CATEGORICAL
            evidence = f"Discrete string/categorical values (unique={unique_count})"

    cardinality_ratio = unique_count / non_missing_count if non_missing_count > 0 else 0.0
    is_high_cardinality = (
        logical_type in {LogicalColumnType.CATEGORICAL, LogicalColumnType.TEXT_LIKE}
        and (
            unique_count >= settings.high_cardinality_threshold
            or cardinality_ratio >= settings.high_cardinality_ratio
        )
    )
    is_potential_identifier = False
    if total_rows >= 5 and unique_count == non_missing_count and non_missing_count >= 5:
        if logical_type in {
            LogicalColumnType.INTEGER,
            LogicalColumnType.CATEGORICAL,
            LogicalColumnType.TEXT_LIKE,
        } and (
            _ID_COLUMN_RE.search(column_name)
            or logical_type != LogicalColumnType.INTEGER
            or non_missing_count == total_rows
        ):
            is_potential_identifier = True
    elif _ID_COLUMN_RE.search(column_name) and cardinality_ratio >= 0.8:
        is_potential_identifier = True

    return (
        logical_type,
        evidence,
        unique_count,
        inconsistent_count,
        is_constant,
        is_near_constant,
        _safe_float(dominant_ratio),
        is_high_cardinality,
        is_potential_identifier,
    )


class DatasetProfiler:
    """Deterministic, read-only D2 profiler publishing F3-compatible DatasetProfiles."""

    def __init__(self, settings: D2ProfilingSettings | None = None) -> None:
        self._settings = settings if settings is not None else D2ProfilingSettings()

    @property
    def settings(self) -> D2ProfilingSettings:
        return self._settings

    def profile_dataset(
        self,
        dataset_manager: DatasetManager,
        *,
        dataset_id: str,
        version_id: str,
        target_column: str,
        task_hint: SupportedTaskHint = SupportedTaskHint.UNSPECIFIED,
        profile_id: str | None = None,
    ) -> DatasetProfile:
        """Load the exact D1 dataset version read-only and compute a DatasetProfile."""
        version_record: DatasetVersionRecord = dataset_manager.get_version(dataset_id, version_id)
        data_path = dataset_manager.resolve_version_file(
            dataset_id,
            version_id,
            verify_integrity=True,
        )
        parsing = version_record.parsing

        if target_column not in parsing.column_names:
            raise DataError(
                make_profiling_error(
                    ProfilingErrorCode.INVALID_TARGET,
                    f"Confirmed target column '{target_column}' does not exist in dataset",
                    category=ErrorCategory.VALIDATION,
                    details={
                        "dataset_id": dataset_id,
                        "version_id": version_id,
                        "target_column": target_column,
                    },
                )
            )

        if parsing.column_count > self._settings.max_columns_to_profile:
            raise DataError(
                make_profiling_error(
                    ProfilingErrorCode.LIMIT_EXCEEDED,
                    "Dataset column count exceeds configured max_columns_to_profile",
                    category=ErrorCategory.RESOURCE,
                    details={
                        "column_count": parsing.column_count,
                        "max_columns_to_profile": self._settings.max_columns_to_profile,
                    },
                )
            )

        try:
            raw_text = data_path.read_text(encoding=parsing.encoding)
        except (OSError, UnicodeDecodeError) as exc:
            raise DataError(
                make_profiling_error(
                    ProfilingErrorCode.DATASET_LOAD_FAILED,
                    "Failed to read verified dataset version file for profiling",
                    category=ErrorCategory.PERSISTENCE,
                    details={
                        "dataset_id": dataset_id,
                        "version_id": version_id,
                        "error_type": type(exc).__name__,
                    },
                )
            ) from exc

        duplicate_headers = _detect_raw_duplicate_headers(raw_text, parsing)

        try:
            read_kwargs: dict[str, Any] = {
                "sep": parsing.delimiter,
                "dtype": str,
                "keep_default_na": False,
                "header": 0 if parsing.has_header else None,
            }
            if not parsing.has_header:
                read_kwargs["names"] = list(parsing.column_names)
            df = pd.read_csv(io.StringIO(raw_text), **read_kwargs)
            if parsing.has_header:
                df.columns = list(parsing.column_names)
        except Exception as exc:  # noqa: BLE001
            raise DataError(
                make_profiling_error(
                    ProfilingErrorCode.DATASET_LOAD_FAILED,
                    f"Failed to parse dataset CSV for profiling: {type(exc).__name__}",
                    category=ErrorCategory.VALIDATION,
                    details={"dataset_id": dataset_id, "version_id": version_id},
                )
            ) from exc

        return self.profile_dataframe(
            df,
            dataset_reference=version_record.to_f3_reference(
                profile_reference=profile_id or _new_profile_id()
            ),
            target_column=target_column,
            task_hint=task_hint,
            duplicate_column_names=duplicate_headers,
            profile_id=profile_id,
        )

    def profile_dataframe(
        self,
        df: pd.DataFrame,
        *,
        dataset_reference: DatasetReference,
        target_column: str,
        task_hint: SupportedTaskHint = SupportedTaskHint.UNSPECIFIED,
        duplicate_column_names: tuple[str, ...] = (),
        profile_id: str | None = None,
    ) -> DatasetProfile:
        """Profile an in-memory DataFrame deterministically without mutating it."""
        start_mono = time.monotonic()
        pid = profile_id or dataset_reference.profile_reference or _new_profile_id()

        if df.empty or len(df.columns) == 0:
            raise DataError(
                make_profiling_error(
                    ProfilingErrorCode.DATASET_LOAD_FAILED,
                    "Cannot profile an empty dataset",
                    category=ErrorCategory.VALIDATION,
                )
            )
        if target_column not in df.columns:
            raise DataError(
                make_profiling_error(
                    ProfilingErrorCode.INVALID_TARGET,
                    f"Confirmed target column '{target_column}' does not exist in dataset",
                    category=ErrorCategory.VALIDATION,
                    details={"target_column": target_column},
                )
            )

        # Deduplicate effective duplicate names defensively on a read-only working view.
        raw_col_list = [str(c) for c in df.columns]
        detected_dups = sorted(
            set(duplicate_column_names)
            | {name for name, cnt in Counter(raw_col_list).items() if cnt > 1}
        )

        row_count = int(len(df))
        col_count = int(len(df.columns))
        memory_bytes = int(df.memory_usage(deep=True).sum())
        missing_tokens = set(self._settings.missing_value_tokens)

        warnings: list[ProfileWarning] = []
        limitations: list[str] = []

        if detected_dups:
            warnings.append(
                ProfileWarning(
                    code=ProfileWarningCode.DUPLICATE_COLUMN_NAMES,
                    severity=WarningSeverity.HIGH,
                    message="Duplicate column names detected in CSV header",
                    affected_columns=tuple(detected_dups),
                    accuracy_label=AccuracyLabel.EXACT,
                )
            )

        # Build trimmed string Series and missingness mask by column position without mutating df.
        clean_strings: list[pd.Series] = []
        missing_masks: list[pd.Series] = []
        for idx in range(col_count):
            series = df.iloc[:, idx].astype(str).str.strip()
            mask = series.isin(missing_tokens)
            clean_strings.append(series)
            missing_masks.append(mask)

        missing_frame = pd.DataFrame({idx: missing_masks[idx] for idx in range(col_count)})
        rows_with_any_missing = int(missing_frame.any(axis=1).sum())
        total_cells = row_count * col_count
        total_missing_cells = int(missing_frame.to_numpy().sum())

        missing_cols_info: list[MissingnessColumnInfo] = []
        fully_empty_cols: list[str] = []
        high_missing_cols: list[str] = []
        col_infos: list[ColumnSchemaInfo] = []

        exact_schema_acc = AccuracyResultMetadata(
            label=AccuracyLabel.EXACT,
            method="full_dataset_scan",
        )

        for pos, col in enumerate(raw_col_list):
            mask = missing_masks[pos]
            missing_cnt = int(mask.sum())
            non_missing_cnt = row_count - missing_cnt
            missing_pct = (missing_cnt / row_count) * 100.0 if row_count > 0 else 0.0
            is_fully_empty = non_missing_cnt == 0
            is_high_missing = (missing_cnt / row_count) >= self._settings.high_missingness_ratio

            if is_fully_empty:
                fully_empty_cols.append(col)
                warnings.append(
                    ProfileWarning(
                        code=ProfileWarningCode.EMPTY_COLUMN,
                        severity=WarningSeverity.HIGH,
                        message=f"Column '{col}' has 100% missing values",
                        affected_columns=(col,),
                        accuracy_label=AccuracyLabel.EXACT,
                    )
                )
            elif is_high_missing:
                high_missing_cols.append(col)
                warnings.append(
                    ProfileWarning(
                        code=ProfileWarningCode.HIGH_MISSINGNESS,
                        severity=WarningSeverity.WARNING,
                        message=f"Column '{col}' has high missingness ({missing_pct:.1f}%)",
                        affected_columns=(col,),
                        accuracy_label=AccuracyLabel.EXACT,
                    )
                )

            missing_cols_info.append(
                MissingnessColumnInfo(
                    column_name=col,
                    missing_count=missing_cnt,
                    non_missing_count=non_missing_cnt,
                    missing_pct=round(missing_pct, 4),
                    is_fully_empty=is_fully_empty,
                    is_high_missingness=is_high_missing,
                )
            )

            non_missing_vals = clean_strings[pos][~mask].tolist()
            (
                logical_type,
                type_evidence,
                unique_cnt,
                inconsistent_cnt,
                is_constant,
                is_near_constant,
                dominant_ratio,
                is_high_card,
                is_id_like,
            ) = _infer_column_type(
                non_missing_vals,
                total_rows=row_count,
                column_name=col,
                settings=self._settings,
            )

            card_ratio = unique_cnt / non_missing_cnt if non_missing_cnt > 0 else 0.0
            col_mem = int(df.iloc[:, pos].memory_usage(deep=True))
            col_infos.append(
                ColumnSchemaInfo(
                    column_name=col,
                    position=pos,
                    physical_dtype=str(df.iloc[:, pos].dtype),
                    logical_type=logical_type,
                    type_evidence=type_evidence,
                    non_missing_count=non_missing_cnt,
                    missing_count=missing_cnt,
                    unique_count=unique_cnt,
                    cardinality_ratio=round(card_ratio, 6),
                    is_empty=is_fully_empty,
                    is_constant=is_constant,
                    is_near_constant=is_near_constant,
                    dominant_ratio=dominant_ratio,
                    is_high_cardinality=is_high_card,
                    is_potential_identifier=is_id_like,
                    inconsistent_type_count=inconsistent_cnt,
                    memory_bytes=col_mem,
                    accuracy=exact_schema_acc,
                )
            )

            if is_constant and not is_fully_empty:
                warnings.append(
                    ProfileWarning(
                        code=ProfileWarningCode.CONSTANT_COLUMN,
                        severity=WarningSeverity.WARNING,
                        message=f"Column '{col}' has a single constant non-missing value",
                        affected_columns=(col,),
                        accuracy_label=AccuracyLabel.EXACT,
                    )
                )
            elif is_near_constant:
                warnings.append(
                    ProfileWarning(
                        code=ProfileWarningCode.NEAR_CONSTANT_COLUMN,
                        severity=WarningSeverity.INFO,
                        message=f"Column '{col}' is near-constant",
                        affected_columns=(col,),
                        accuracy_label=AccuracyLabel.EXACT,
                    )
                )
            if is_high_card:
                warnings.append(
                    ProfileWarning(
                        code=ProfileWarningCode.HIGH_CARDINALITY,
                        severity=WarningSeverity.INFO,
                        message=f"Column '{col}' has high cardinality ({unique_cnt} unique)",
                        affected_columns=(col,),
                        accuracy_label=AccuracyLabel.EXACT,
                    )
                )
            if is_id_like and col != target_column:
                warnings.append(
                    ProfileWarning(
                        code=ProfileWarningCode.POTENTIAL_IDENTIFIER,
                        severity=WarningSeverity.WARNING,
                        message=f"Column '{col}' exhibits identifier-like characteristics",
                        affected_columns=(col,),
                        accuracy_label=AccuracyLabel.EXACT,
                    )
                )
            if inconsistent_cnt > 0:
                warnings.append(
                    ProfileWarning(
                        code=ProfileWarningCode.INCONSISTENT_TYPES,
                        severity=WarningSeverity.WARNING,
                        message=(
                            f"Column '{col}' contains {inconsistent_cnt} type-inconsistent values"
                        ),
                        affected_columns=(col,),
                        accuracy_label=AccuracyLabel.EXACT,
                    )
                )

        # Co-missingness patterns: columns sharing identical non-trivial missingness masks.
        pattern_groups: dict[bytes, list[str]] = {}
        for pos, col in enumerate(raw_col_list):
            if missing_masks[pos].any():
                sig = missing_masks[pos].to_numpy(dtype=np.uint8).tobytes()
                pattern_groups.setdefault(sig, []).append(col)
        co_missing_groups = tuple(
            tuple(cols) for cols in pattern_groups.values() if len(cols) > 1
        )

        missingness_summary = MissingnessSummary(
            total_cells=total_cells,
            total_missing_cells=total_missing_cells,
            overall_missing_pct=round(
                (total_missing_cells / total_cells) * 100.0 if total_cells > 0 else 0.0, 4
            ),
            rows_with_any_missing=rows_with_any_missing,
            rows_with_any_missing_pct=round(
                (rows_with_any_missing / row_count) * 100.0 if row_count > 0 else 0.0, 4
            ),
            fully_empty_columns=tuple(fully_empty_cols),
            high_missingness_columns=tuple(high_missing_cols),
            co_missing_column_groups=co_missing_groups,
            columns=tuple(missing_cols_info),
            accuracy=exact_schema_acc,
        )

        # Exact duplicate-row check within configured bounds.
        if (
            row_count <= self._settings.max_exact_duplicate_rows
            and total_cells <= self._settings.max_exact_duplicate_cells
        ):
            normalized_df = pd.DataFrame(
                {idx: clean_strings[idx] for idx in range(col_count)}
            )
            dup_count = int(normalized_df.duplicated(keep="first").sum())
            dup_pct = round((dup_count / row_count) * 100.0, 4)
            dup_row_acc = AccuracyResultMetadata(
                label=AccuracyLabel.EXACT,
                method="full_dataset_exact_row_hash",
            )
            if dup_count > 0:
                warnings.append(
                    ProfileWarning(
                        code=ProfileWarningCode.DUPLICATE_ROWS,
                        severity=WarningSeverity.INFO,
                        message=(
                            f"Detected {dup_count} exact duplicate rows ({dup_pct:.2f}%); "
                            "preserved without automatic removal"
                        ),
                        accuracy_label=AccuracyLabel.EXACT,
                    )
                )
        else:
            dup_count = None
            dup_pct = None
            reason = (
                "Exact duplicate-row scan skipped because dataset exceeds "
                "max_exact_duplicate_rows or max_exact_duplicate_cells"
            )
            dup_row_acc = AccuracyResultMetadata(
                label=AccuracyLabel.INCOMPLETE,
                method="skipped_resource_bound",
                reason=reason,
            )
            limitations.append(reason)
            warnings.append(
                ProfileWarning(
                    code=ProfileWarningCode.INCOMPLETE_CHECK,
                    severity=WarningSeverity.WARNING,
                    message=reason,
                    accuracy_label=AccuracyLabel.INCOMPLETE,
                )
            )

        # Decide hybrid sampling for expensive distribution & correlation computations.
        sampling_params: SamplingParameters | None = None
        if row_count > self._settings.sampling_row_threshold:
            effective_n = min(self._settings.sample_size, row_count)
            sampling_params = SamplingParameters(
                strategy=SamplingStrategy.SIMPLE_RANDOM,
                sample_size=effective_n,
                population_size=row_count,
                random_seed=self._settings.sampling_seed,
                fraction=round(effective_n / row_count, 6),
            )
            dist_acc = AccuracyResultMetadata(
                label=AccuracyLabel.ESTIMATED,
                method="deterministic_simple_random_sample",
                sampling=sampling_params,
            )
            sample_indices = df.sample(
                n=effective_n, random_state=self._settings.sampling_seed
            ).index
            limitations.append(
                f"Distribution summaries estimated from {effective_n}/{row_count} "
                f"rows (seed={self._settings.sampling_seed})"
            )
            warnings.append(
                ProfileWarning(
                    code=ProfileWarningCode.SAMPLING_APPLIED,
                    severity=WarningSeverity.INFO,
                    message=(
                        f"Hybrid sampling applied for distributions ({effective_n} of "
                        f"{row_count} rows, seed={self._settings.sampling_seed})"
                    ),
                    accuracy_label=AccuracyLabel.ESTIMATED,
                )
            )
        else:
            dist_acc = AccuracyResultMetadata(
                label=AccuracyLabel.EXACT,
                method="full_dataset_computation",
            )
            sample_indices = df.index

        # Check time budget before statistical distributions.
        numeric_summaries: list[NumericSummary] = []
        categorical_summaries: list[CategoricalSummary] = []
        numeric_series_map: dict[str, pd.Series] = {}
        timed_out = False

        if (time.monotonic() - start_mono) > self._settings.max_profiling_seconds:
            timed_out = True

        if not timed_out:
            for col_info in col_infos:
                if (time.monotonic() - start_mono) > self._settings.max_profiling_seconds:
                    timed_out = True
                    break
                pos = col_info.position
                col = col_info.column_name
                sample_strings = clean_strings[pos].loc[sample_indices]
                sample_mask = missing_masks[pos].loc[sample_indices]
                valid_sample = sample_strings[~sample_mask]

                if col_info.logical_type in {LogicalColumnType.INTEGER, LogicalColumnType.FLOAT}:
                    num_vals = pd.to_numeric(valid_sample, errors="coerce").dropna()
                    num_vals = num_vals[np.isfinite(num_vals)]
                    if col not in numeric_series_map:
                        numeric_series_map[col] = pd.to_numeric(
                            clean_strings[pos].loc[sample_indices].where(~sample_mask),
                            errors="coerce",
                        )
                    if len(num_vals) > 0:
                        q25 = float(num_vals.quantile(0.25))
                        med = float(num_vals.quantile(0.50))
                        q75 = float(num_vals.quantile(0.75))
                        iqr = q75 - q25
                        lower_fence = q25 - self._settings.iqr_multiplier * iqr
                        upper_fence = q75 + self._settings.iqr_multiplier * iqr
                        out_cnt = int(((num_vals < lower_fence) | (num_vals > upper_fence)).sum())
                        out_pct = (out_cnt / len(num_vals)) * 100.0
                        outlier_ind = OutlierIndicator(
                            method="iqr",
                            multiplier=self._settings.iqr_multiplier,
                            lower_fence=_safe_float(lower_fence),
                            upper_fence=_safe_float(upper_fence),
                            outlier_count=out_cnt,
                            outlier_pct=round(out_pct, 4),
                        )
                        if out_cnt > 0 and col != target_column:
                            warnings.append(
                                ProfileWarning(
                                    code=ProfileWarningCode.OUTLIERS_DETECTED,
                                    severity=WarningSeverity.INFO,
                                    message=(
                                        f"Column '{col}' has {out_cnt} IQR outlier indicator(s)"
                                    ),
                                    affected_columns=(col,),
                                    accuracy_label=dist_acc.label,
                                )
                            )
                        skew_val = _safe_float(num_vals.skew()) if len(num_vals) >= 3 else None
                        std_val = _safe_float(num_vals.std(ddof=1)) if len(num_vals) >= 2 else 0.0
                        numeric_summaries.append(
                            NumericSummary(
                                column_name=col,
                                count=int(len(num_vals)),
                                mean=_safe_float(num_vals.mean()),
                                std=std_val,
                                min_value=_safe_float(num_vals.min()),
                                q25=_safe_float(q25),
                                median=_safe_float(med),
                                q75=_safe_float(q75),
                                max_value=_safe_float(num_vals.max()),
                                skewness=skew_val,
                                outlier_indicator=outlier_ind,
                                accuracy=dist_acc,
                            )
                        )
                    else:
                        numeric_summaries.append(
                            NumericSummary(
                                column_name=col,
                                count=0,
                                accuracy=dist_acc,
                            )
                        )
                elif col_info.logical_type in {
                    LogicalColumnType.CATEGORICAL,
                    LogicalColumnType.BOOLEAN,
                    LogicalColumnType.DATE_LIKE,
                    LogicalColumnType.TEXT_LIKE,
                }:
                    cnt = int(len(valid_sample))
                    val_counts = valid_sample.value_counts()
                    uniq = int(len(val_counts))
                    c_ratio = uniq / cnt if cnt > 0 else 0.0
                    rare_cnt = int((val_counts < self._settings.rare_class_min_count).sum())
                    suppress = col_info.is_high_cardinality or col_info.is_potential_identifier
                    suppression_reason = None
                    top_cats: list[CategoryFrequency] = []
                    if suppress:
                        suppression_reason = (
                            "Top category values suppressed for high-cardinality or "
                            "identifier column"
                        )
                    else:
                        for cat_val, cat_cnt in val_counts.head(
                            self._settings.max_top_categories
                        ).items():
                            top_cats.append(
                                CategoryFrequency(
                                    value=str(cat_val)[:128],
                                    count=int(cat_cnt),
                                    ratio=round(int(cat_cnt) / cnt, 6),
                                )
                            )
                    lengths = valid_sample.str.len()
                    categorical_summaries.append(
                        CategoricalSummary(
                            column_name=col,
                            count=cnt,
                            unique_count=uniq,
                            cardinality_ratio=round(c_ratio, 6),
                            is_high_cardinality=col_info.is_high_cardinality,
                            rare_category_count=rare_cnt,
                            top_categories=tuple(top_cats),
                            top_categories_suppressed=suppress,
                            suppression_reason=suppression_reason,
                            avg_string_length=_safe_float(lengths.mean()) if cnt > 0 else None,
                            max_string_length=int(lengths.max()) if cnt > 0 else None,
                            accuracy=dist_acc,
                        )
                    )

        if timed_out:
            timeout_reason = (
                "Profiling exceeded max_profiling_seconds "
                f"({self._settings.max_profiling_seconds}s)"
            )
            dist_acc = AccuracyResultMetadata(
                label=AccuracyLabel.INCOMPLETE,
                method="time_bounded_scan",
                reason=timeout_reason,
            )
            limitations.append(timeout_reason)
            warnings.append(
                ProfileWarning(
                    code=ProfileWarningCode.INCOMPLETE_CHECK,
                    severity=WarningSeverity.WARNING,
                    message=timeout_reason,
                    accuracy_label=AccuracyLabel.INCOMPLETE,
                )
            )
            redundant_acc = dist_acc
            redundant_pairs: tuple[tuple[str, str, float], ...] = ()
        else:
            # Compute pairwise redundant numeric features on the distribution frame.
            redundant_list: list[tuple[str, str, float]] = []
            num_features = [c for c in numeric_series_map if c != target_column]
            if len(num_features) >= 2:
                num_df = pd.DataFrame({c: numeric_series_map[c] for c in num_features})
                corr_matrix = num_df.corr().abs()
                for i in range(len(num_features)):
                    for j in range(i + 1, len(num_features)):
                        c1, c2 = num_features[i], num_features[j]
                        r_val = _safe_float(corr_matrix.loc[c1, c2])
                        if (
                            r_val is not None
                            and r_val >= self._settings.redundant_feature_correlation_threshold
                        ):
                            redundant_list.append((c1, c2, round(r_val, 6)))
            redundant_pairs = tuple(redundant_list)
            redundant_acc = dist_acc
            if redundant_pairs:
                affected_red = tuple(sorted({c for p in redundant_pairs for c in p[:2]}))
                warnings.append(
                    ProfileWarning(
                        code=ProfileWarningCode.REDUNDANT_FEATURES,
                        severity=WarningSeverity.INFO,
                        message="Highly correlated numeric feature pair(s) detected",
                        affected_columns=affected_red,
                        accuracy_label=redundant_acc.label,
                    )
                )

        dup_summary = DuplicateIntegritySummary(
            exact_duplicate_row_count=dup_count,
            exact_duplicate_row_pct=dup_pct,
            duplicate_rows_accuracy=dup_row_acc,
            duplicate_column_names=tuple(detected_dups),
            redundant_feature_pairs=redundant_pairs,
            redundant_features_accuracy=redundant_acc,
        )

        # D2.4 Target profiling & potential leakage indicators (strictly full-data target counts).
        target_info = next(c for c in col_infos if c.column_name == target_column)
        target_pos = target_info.position
        target_mask = missing_masks[target_pos]
        target_valid = clean_strings[target_pos][~target_mask]
        target_missing_pct = (
            (target_info.missing_count / row_count) * 100.0 if row_count > 0 else 0.0
        )

        if target_info.missing_count > 0:
            warnings.append(
                ProfileWarning(
                    code=ProfileWarningCode.TARGET_MISSINGNESS,
                    severity=(
                        WarningSeverity.HIGH
                        if target_missing_pct >= 20.0
                        else WarningSeverity.WARNING
                    ),
                    message=(
                        f"Confirmed target '{target_column}' has "
                        f"{target_info.missing_count} missing values ({target_missing_pct:.2f}%)"
                    ),
                    affected_columns=(target_column,),
                    accuracy_label=AccuracyLabel.EXACT,
                )
            )

        target_profile = self._build_target_profile(
            target_column=target_column,
            target_info=target_info,
            target_valid=target_valid,
            target_missing_pct=target_missing_pct,
            task_hint=task_hint,
            numeric_summaries=numeric_summaries,
            warnings=warnings,
        )
        target_acc = target_profile.accuracy

        leakage_indicators = self._detect_leakage_indicators(
            target_column=target_column,
            target_info=target_info,
            col_infos=col_infos,
            clean_strings=clean_strings,
            missing_masks=missing_masks,
            sample_indices=sample_indices,
            row_count=row_count,
            warnings=warnings,
        )

        overall_status = (
            ProfilingStatus.PARTIAL
            if any(
                acc.label == AccuracyLabel.INCOMPLETE
                for acc in (exact_schema_acc, dup_row_acc, dist_acc, target_acc)
            )
            else ProfilingStatus.COMPLETE
        )

        _PROFILING_LOGGER.info(
            "dataset_profiled dataset_id=%s version_id=%s status=%s rows=%d cols=%d "
            "dist_accuracy=%s warnings=%d",
            dataset_reference.dataset_id,
            dataset_reference.dataset_version,
            overall_status.value,
            row_count,
            col_count,
            dist_acc.label.value,
            len(warnings),
        )

        return DatasetProfile(
            profile_id=pid,
            dataset_reference=dataset_reference,
            confirmed_target_column=target_column,
            row_count=row_count,
            column_count=col_count,
            memory_footprint_bytes=memory_bytes,
            profiler_version=self._settings.profiler_version,
            profiled_at=utc_now(),
            status=overall_status,
            schema_accuracy=exact_schema_acc,
            distributions_accuracy=dist_acc,
            target_accuracy=target_acc,
            sampling_parameters=sampling_params,
            columns=tuple(col_infos),
            missingness=missingness_summary,
            duplicates=dup_summary,
            numeric_summaries=tuple(numeric_summaries),
            categorical_summaries=tuple(categorical_summaries),
            target_profile=target_profile,
            leakage_indicators=tuple(leakage_indicators),
            warnings=tuple(warnings),
            limitations=tuple(limitations),
        )

    def _build_target_profile(
        self,
        *,
        target_column: str,
        target_info: ColumnSchemaInfo,
        target_valid: pd.Series,
        target_missing_pct: float,
        task_hint: SupportedTaskHint,
        numeric_summaries: list[NumericSummary],
        warnings: list[ProfileWarning],
    ) -> TargetProfile:
        target_acc = AccuracyResultMetadata(
            label=AccuracyLabel.EXACT,
            method="full_dataset_target_scan",
        )
        non_missing_cnt = len(target_valid)
        num_parsed = pd.to_numeric(target_valid, errors="coerce")
        finite_num_mask = num_parsed.notna() & np.isfinite(num_parsed)
        numeric_validity_ratio = (
            round(float(finite_num_mask.sum()) / non_missing_cnt, 6)
            if non_missing_cnt > 0
            else 0.0
        )

        treat_as_classification = task_hint == SupportedTaskHint.CLASSIFICATION or (
            task_hint != SupportedTaskHint.REGRESSION
            and target_info.logical_type
            in {LogicalColumnType.CATEGORICAL, LogicalColumnType.BOOLEAN}
        )

        class_counts: dict[str, int] = {}
        class_ratios: dict[str, float] = {}
        rare_classes: list[str] = []
        imbalance_ratio: float | None = None
        is_imbalanced = False

        if (treat_as_classification or target_info.unique_count <= 20) and non_missing_cnt > 0:
            vc = target_valid.value_counts()
            if len(vc) <= self._settings.high_cardinality_threshold:
                for cls_val, cnt in vc.items():
                    key = str(cls_val)
                    cnt_i = int(cnt)
                    ratio = cnt_i / non_missing_cnt
                    class_counts[key] = cnt_i
                    class_ratios[key] = round(ratio, 6)
                    if (
                        cnt_i < self._settings.rare_class_min_count
                        or ratio < self._settings.rare_class_min_ratio
                    ):
                        rare_classes.append(key)
                if len(vc) >= 2:
                    max_c = int(vc.iloc[0])
                    min_c = int(vc.iloc[-1])
                    if min_c > 0:
                        imbalance_ratio = round(max_c / min_c, 4)
                        is_imbalanced = imbalance_ratio >= self._settings.imbalance_ratio_threshold

        if is_imbalanced:
            warnings.append(
                ProfileWarning(
                    code=ProfileWarningCode.CLASS_IMBALANCE,
                    severity=WarningSeverity.WARNING,
                    message=(
                        f"Target '{target_column}' exhibits class imbalance "
                        f"(ratio={imbalance_ratio})"
                    ),
                    affected_columns=(target_column,),
                    accuracy_label=AccuracyLabel.EXACT,
                )
            )
        if rare_classes and treat_as_classification:
            warnings.append(
                ProfileWarning(
                    code=ProfileWarningCode.RARE_CLASSES,
                    severity=WarningSeverity.WARNING,
                    message=f"Target '{target_column}' has {len(rare_classes)} rare class(es)",
                    affected_columns=(target_column,),
                    accuracy_label=AccuracyLabel.EXACT,
                )
            )

        target_num_summary = next(
            (ns for ns in numeric_summaries if ns.column_name == target_column), None
        )

        return TargetProfile(
            target_column=target_column,
            logical_type=target_info.logical_type,
            non_missing_count=target_info.non_missing_count,
            missing_count=target_info.missing_count,
            missing_pct=round(target_missing_pct, 4),
            unique_count=target_info.unique_count,
            class_counts=class_counts,
            class_ratios=class_ratios,
            rare_classes=tuple(rare_classes),
            imbalance_ratio=imbalance_ratio,
            is_imbalanced=is_imbalanced,
            numeric_summary=target_num_summary,
            numeric_validity_ratio=_safe_float(numeric_validity_ratio),
            accuracy=target_acc,
        )

    def _detect_leakage_indicators(
        self,
        *,
        target_column: str,
        target_info: ColumnSchemaInfo,
        col_infos: list[ColumnSchemaInfo],
        clean_strings: list[pd.Series],
        missing_masks: list[pd.Series],
        sample_indices: pd.Index,
        row_count: int,
        warnings: list[ProfileWarning],
    ) -> list[LeakageIndicator]:
        indicators: list[LeakageIndicator] = []
        target_pos = target_info.position
        target_sample = clean_strings[target_pos].loc[sample_indices]
        target_missing = missing_masks[target_pos].loc[sample_indices]
        target_num = pd.to_numeric(target_sample.where(~target_missing), errors="coerce")

        for col_info in col_infos:
            col = col_info.column_name
            pos = col_info.position
            if col == target_column:
                continue

            if _LEAKAGE_NAME_RE.search(col):
                indicators.append(
                    LeakageIndicator(
                        column_name=col,
                        indicator_kind="suspicious_column_name",
                        evidence=f"Column name '{col}' matches post-outcome/target-like pattern",
                    )
                )

            if col_info.is_potential_identifier:
                indicators.append(
                    LeakageIndicator(
                        column_name=col,
                        indicator_kind="identifier_like_feature",
                        evidence=(
                            f"Column '{col}' appears identifier-like and could leak record order "
                            "or identity"
                        ),
                    )
                )

            feat_sample = clean_strings[pos].loc[sample_indices]
            feat_missing = missing_masks[pos].loc[sample_indices]
            both_valid = (~target_missing) & (~feat_missing)
            if int(both_valid.sum()) >= 5:
                exact_match_ratio = float(
                    (feat_sample[both_valid] == target_sample[both_valid]).mean()
                )
                if exact_match_ratio >= self._settings.leakage_exact_match_threshold:
                    indicators.append(
                        LeakageIndicator(
                            column_name=col,
                            indicator_kind="near_exact_target_match",
                            signal_strength=round(exact_match_ratio, 6),
                            evidence=(
                                f"Column '{col}' matches target on "
                                f"{exact_match_ratio * 100:.1f}% of valid rows"
                            ),
                        )
                    )
                    continue

                if (
                    col_info.logical_type in {LogicalColumnType.INTEGER, LogicalColumnType.FLOAT}
                    and target_info.logical_type
                    in {LogicalColumnType.INTEGER, LogicalColumnType.FLOAT}
                ):
                    feat_num = pd.to_numeric(feat_sample.where(~feat_missing), errors="coerce")
                    aligned = pd.DataFrame({"f": feat_num, "t": target_num}).dropna()
                    if (
                        len(aligned) >= 5
                        and aligned["f"].nunique() > 1
                        and aligned["t"].nunique() > 1
                    ):
                        corr = _safe_float(abs(aligned["f"].corr(aligned["t"])))
                        if (
                            corr is not None
                            and corr >= self._settings.leakage_correlation_threshold
                        ):
                            indicators.append(
                                LeakageIndicator(
                                    column_name=col,
                                    indicator_kind="high_target_correlation",
                                    signal_strength=round(corr, 6),
                                    evidence=(
                                        f"Absolute Pearson correlation with target is {corr:.4f}"
                                    ),
                                )
                            )

        if indicators:
            leakage_cols = tuple(sorted({i.column_name for i in indicators}))
            warnings.append(
                ProfileWarning(
                    code=ProfileWarningCode.POTENTIAL_LEAKAGE,
                    severity=WarningSeverity.WARNING,
                    message=(
                        f"Flagged {len(leakage_cols)}"
                        " feature(s) with potential leakage or identifier indicators"
                    ),
                    affected_columns=leakage_cols,
                    accuracy_label=AccuracyLabel.ESTIMATED
                    if len(sample_indices) < row_count
                    else AccuracyLabel.EXACT,
                )
            )
        return indicators
