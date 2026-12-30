"""D4.3 Adaptive LLM Context Minimization & Sanitization (XIV-41)."""

from __future__ import annotations

import io
import re
import uuid
from collections.abc import Mapping

import pandas as pd

from agentic_automl.contracts import ErrorCategory
from agentic_automl.data import (
    DatasetManager,
    DatasetProfile,
    DatasetVersionRecord,
    LogicalColumnType,
)
from agentic_automl.privacy.mappings import ProtectedMappingStore
from agentic_automl.privacy.schemas import (
    ColumnPrivacyClassification,
    ContextLevel,
    PrivacyClassification,
    PrivacyError,
    PrivacyErrorCode,
    ProtectedAliasMapping,
    ProtectedMappingReference,
    SanitizationMethod,
    SanitizedColumnContext,
    SanitizedContextPayload,
    make_privacy_error,
)
from agentic_automl.privacy.settings import PrivacySettings


def _generalize_numeric(value: str) -> str:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "<NUM_GENERALIZED>"
    if num == 0:
        return "0"
    mag = 10 ** max(0, int(len(str(int(abs(num)))) - 1))
    low = int(num // mag) * mag
    high = low + mag
    return f"[{low}, {high})"


def _sanitize_warning_text(
    message: str,
    original_to_alias: Mapping[str, str],
) -> str:
    sanitized = message
    for orig in sorted(original_to_alias, key=len, reverse=True):
        alias = original_to_alias[orig]
        sanitized = re.sub(
            rf"(?<![A-Za-z0-9_]){re.escape(orig)}(?![A-Za-z0-9_])",
            alias,
            sanitized,
        )
    return sanitized


def build_sanitized_context(
    dataset_manager: DatasetManager,
    *,
    version_record: DatasetVersionRecord,
    profile: DatasetProfile,
    classifications: tuple[ColumnPrivacyClassification, ...],
    mapping_store: ProtectedMappingStore,
    settings: PrivacySettings | None = None,
    include_samples: bool = False,
    sample_justification: str | None = None,
    column_method_overrides: Mapping[str, SanitizationMethod] | None = None,
) -> tuple[SanitizedContextPayload, ProtectedMappingReference]:
    """Generate metadata-first sanitized LLM context and persist protected alias mapping."""
    cfg = settings if settings is not None else PrivacySettings()
    prof_ref = profile.dataset_reference

    if (
        prof_ref.dataset_id != version_record.dataset_id
        or prof_ref.dataset_version != version_record.version_id
    ):
        raise PrivacyError(
            make_privacy_error(
                PrivacyErrorCode.DATASET_MISMATCH,
                "Profile dataset/version does not match version_record in sanitization",
                category=ErrorCategory.VALIDATION,
            )
        )

    if include_samples:
        if not cfg.allow_representative_samples:
            raise PrivacyError(
                make_privacy_error(
                    PrivacyErrorCode.SANITIZATION_FAILED,
                    "Representative sanitized samples are disabled by configuration",
                    category=ErrorCategory.PRIVACY,
                )
            )
        if not sample_justification or not sample_justification.strip():
            raise PrivacyError(
                make_privacy_error(
                    PrivacyErrorCode.SANITIZATION_FAILED,
                    "Representative samples require an explicit downstream reasoning justification",
                    category=ErrorCategory.VALIDATION,
                )
            )

    class_by_col = {c.column_name: c for c in classifications}
    missing_cols = [c.column_name for c in profile.columns if c.column_name not in class_by_col]
    if missing_cols:
        raise PrivacyError(
            make_privacy_error(
                PrivacyErrorCode.SANITIZATION_FAILED,
                "Missing privacy classifications for one or more profiled columns",
                category=ErrorCategory.VALIDATION,
                details={"missing_columns": missing_cols},
            )
        )

    # Build deterministic aliases stored ONLY in ProtectedMappingStore.
    original_to_alias: dict[str, str] = {}
    alias_to_original: dict[str, str] = {}
    feat_idx = 1
    for col_info in profile.columns:
        col = col_info.column_name
        if col == profile.confirmed_target_column:
            alias = "TARGET"
        else:
            alias = f"FEATURE_{feat_idx:02d}"
            feat_idx += 1
        original_to_alias[col] = alias
        alias_to_original[alias] = col

    mapping = ProtectedAliasMapping(
        mapping_id=f"map_{uuid.uuid4().hex[:12]}",
        dataset_id=version_record.dataset_id,
        dataset_version=version_record.version_id,
        fingerprint_sha256=version_record.content_hash,
        policy_version=cfg.policy_version,
        original_to_alias=original_to_alias,
        alias_to_original=alias_to_original,
    )
    mapping_ref = mapping_store.save_mapping(mapping)

    miss_by_col = {m.column_name: m for m in profile.missingness.columns}
    num_by_col = {n.column_name: n for n in profile.numeric_summaries}
    cat_by_col = {c.column_name: c for c in profile.categorical_summaries}
    method_overrides = dict(column_method_overrides or {})

    sanitized_columns: list[SanitizedColumnContext] = []
    col_primary_method: dict[str, SanitizationMethod] = {}

    for col_info in profile.columns:
        col = col_info.column_name
        alias = original_to_alias[col]
        cls = class_by_col[col]
        is_sensitive = (
            cls.effective_classification != PrivacyClassification.NO_INDICATOR_DETECTED
            or cls.mandatory_value_protection_active
        )

        methods: list[SanitizationMethod] = [SanitizationMethod.COLUMN_ALIASING]
        agg: dict[str, object] = {}
        excluded = False

        chosen_override = method_overrides.get(col)
        if chosen_override == SanitizationMethod.EXCLUSION and not cls.is_target_column:
            methods.append(SanitizationMethod.EXCLUSION)
            excluded = True
            col_primary_method[col] = SanitizationMethod.EXCLUSION
        elif is_sensitive:
            if chosen_override in {
                SanitizationMethod.VALUE_SUPPRESSION,
                SanitizationMethod.TYPE_SUBSTITUTION,
                SanitizationMethod.AGGREGATION,
                SanitizationMethod.GENERALIZATION,
                SanitizationMethod.EXCLUSION,
            }:
                if chosen_override == SanitizationMethod.EXCLUSION and not cls.is_target_column:
                    excluded = True
                methods.append(chosen_override)
                col_primary_method[col] = chosen_override
            elif col_info.logical_type in {LogicalColumnType.INTEGER, LogicalColumnType.FLOAT}:
                methods.append(SanitizationMethod.AGGREGATION)
                col_primary_method[col] = SanitizationMethod.AGGREGATION
            else:
                methods.append(SanitizationMethod.VALUE_SUPPRESSION)
                col_primary_method[col] = SanitizationMethod.VALUE_SUPPRESSION
        else:
            col_primary_method[col] = (
                chosen_override if chosen_override is not None else SanitizationMethod.NONE
            )
            if chosen_override is not None and chosen_override != SanitizationMethod.NONE:
                methods.append(chosen_override)

        if not excluded:
            if col in num_by_col:
                ns = num_by_col[col]
                agg = {
                    "kind": "numeric_aggregate",
                    "count": ns.count,
                    "mean": ns.mean,
                    "std": ns.std,
                    "min": ns.min_value,
                    "median": ns.median,
                    "max": ns.max_value,
                }
            elif col in cat_by_col:
                cs = cat_by_col[col]
                agg = {
                    "kind": "categorical_aggregate",
                    "count": cs.count,
                    "unique_count": cs.unique_count,
                    "is_high_cardinality": cs.is_high_cardinality,
                    "rare_category_count": cs.rare_category_count,
                }
                # Only expose bounded category labels if column is non-sensitive,
                # non-high-cardinality, non-ID, and not suppressed.
                if (
                    not is_sensitive
                    and not cs.top_categories_suppressed
                    and not col_info.is_potential_identifier
                ):
                    agg["top_category_counts"] = [
                        {"label": tc.value, "count": tc.count, "ratio": tc.ratio}
                        for tc in cs.top_categories
                    ]

        miss_pct = miss_by_col[col].missing_pct if col in miss_by_col else 0.0
        sanitized_columns.append(
            SanitizedColumnContext(
                column_alias=alias,
                role="target" if cls.is_target_column else "feature",
                logical_type=col_info.logical_type,
                missing_pct=miss_pct,
                unique_count=col_info.unique_count,
                privacy_classification=cls.effective_classification,
                sanitization_methods=tuple(dict.fromkeys(methods)),
                aggregate_summary=agg,
                excluded_from_context=excluded,
            )
        )

    sanitized_samples: list[dict[str, object]] = []
    context_level = ContextLevel.METADATA_ONLY
    if include_samples:
        context_level = ContextLevel.METADATA_WITH_SANITIZED_SAMPLES
        data_path = dataset_manager.resolve_version_file(
            version_record.dataset_id, version_record.version_id, verify_integrity=True
        )
        parsing = version_record.parsing
        raw_text = data_path.read_text(encoding=parsing.encoding)
        read_kwargs: dict[str, object] = {
            "sep": parsing.delimiter,
            "dtype": str,
            "keep_default_na": False,
            "nrows": cfg.max_representative_sample_rows,
            "header": 0 if parsing.has_header else None,
        }
        if not parsing.has_header:
            read_kwargs["names"] = list(parsing.column_names)
        df_sample = pd.read_csv(io.StringIO(raw_text), **read_kwargs)
        if parsing.has_header:
            df_sample.columns = list(parsing.column_names)

        for row_idx in range(len(df_sample)):
            out_row: dict[str, object] = {}
            for col_info in profile.columns:
                col = col_info.column_name
                alias = original_to_alias[col]
                cls = class_by_col[col]
                method = col_primary_method[col]
                if method == SanitizationMethod.EXCLUSION:
                    continue
                raw_val = str(df_sample.iloc[row_idx][col]).strip()
                is_sensitive = (
                    cls.effective_classification != PrivacyClassification.NO_INDICATOR_DETECTED
                    or cls.mandatory_value_protection_active
                )
                if is_sensitive:
                    if method == SanitizationMethod.TYPE_SUBSTITUTION:
                        out_row[alias] = f"<{col_info.logical_type.value.upper()}>"
                    elif method == SanitizationMethod.GENERALIZATION and col_info.logical_type in {
                        LogicalColumnType.INTEGER,
                        LogicalColumnType.FLOAT,
                    }:
                        out_row[alias] = _generalize_numeric(raw_val)
                    else:
                        out_row[alias] = "<REDACTED>"
                elif method == SanitizationMethod.GENERALIZATION and col_info.logical_type in {
                    LogicalColumnType.INTEGER,
                    LogicalColumnType.FLOAT,
                }:
                    out_row[alias] = _generalize_numeric(raw_val)
                elif method == SanitizationMethod.TYPE_SUBSTITUTION:
                    out_row[alias] = f"<{col_info.logical_type.value.upper()}>"
                elif method == SanitizationMethod.VALUE_SUPPRESSION:
                    out_row[alias] = "<SUPPRESSED>"
                else:
                    out_row[alias] = raw_val
            sanitized_samples.append(out_row)

    sanitized_warnings = tuple(
        _sanitize_warning_text(pw.message, original_to_alias) for pw in profile.warnings
    )

    payload = SanitizedContextPayload(
        dataset_reference=profile.dataset_reference,
        profile_id=profile.profile_id,
        policy_version=cfg.policy_version,
        context_level=context_level,
        sample_justification=sample_justification.strip() if sample_justification else None,
        row_count=profile.row_count,
        column_count=profile.column_count,
        target_alias=original_to_alias[profile.confirmed_target_column],
        accuracy_summary={
            "schema": profile.schema_accuracy.label,
            "distributions": profile.distributions_accuracy.label,
            "target": profile.target_accuracy.label,
            "duplicates": profile.duplicates.duplicate_rows_accuracy.label,
        },
        columns=tuple(sanitized_columns),
        sanitized_warnings=sanitized_warnings,
        sanitized_samples=tuple(sanitized_samples),
    )
    return payload, mapping_ref
