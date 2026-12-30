"""Deterministic D4.1 Sensitive Information Detection (XIV-39)."""

from __future__ import annotations

import io
import logging
import re
from collections.abc import Mapping, Sequence

import pandas as pd

from agentic_automl.contracts import ErrorCategory
from agentic_automl.data import DatasetManager, DatasetProfile, LogicalColumnType
from agentic_automl.privacy.schemas import (
    DetectionMethod,
    DetectionReport,
    PrivacyError,
    PrivacyErrorCode,
    SensitiveCategory,
    SensitiveFinding,
    make_privacy_error,
)
from agentic_automl.privacy.settings import PrivacySettings

_PRIVACY_LOGGER = logging.getLogger("agentic_automl.privacy.detection")

# Column-name rules grouped by D4.1 category.
_COLUMN_NAME_RULES: tuple[tuple[SensitiveCategory, re.Pattern[str], str], ...] = (
    (
        SensitiveCategory.DIRECT_IDENTIFIER,
        re.compile(
            r"(?:^|_)(?:e[-_]?mail|phone|mobile|tel|telephone|full_?name|first_?name|"
            r"last_?name|surname|customer_?name|user_?name|contact)(?:$|_)",
            re.IGNORECASE,
        ),
        "Column name matches direct identifier pattern",
    ),
    (
        SensitiveCategory.IDENTITY_DOCUMENT,
        re.compile(
            r"(?:^|_)(?:ssn|social_?security|passport|national_?id|driver_?licen[cs]e|"
            r"tax_?id|tin|nin|aadhaar)(?:$|_)",
            re.IGNORECASE,
        ),
        "Column name matches government/identity document pattern",
    ),
    (
        SensitiveCategory.LOCATION,
        re.compile(
            r"(?:^|_)(?:street|address|addr|postal|zip_?code|postcode|home_?address|"
            r"gps|lat(?:itude)?|lon(?:gitude)?)(?:$|_)",
            re.IGNORECASE,
        ),
        "Column name matches location/address pattern",
    ),
    (
        SensitiveCategory.FINANCIAL,
        re.compile(
            r"(?:^|_)(?:iban|swift|bic|bank_?account|account_?num(?:ber)?|routing_?num|"
            r"card_?num(?:ber)?|credit_?card|debit_?card|cvv|pan)(?:$|_)",
            re.IGNORECASE,
        ),
        "Column name matches financial identifier pattern",
    ),
    (
        SensitiveCategory.HEALTH,
        re.compile(
            r"(?:^|_)(?:diagnosis|medical|icd_?\d*|patient|prescription|medication|"
            r"blood_?type|health_?condition|clinical)(?:$|_)",
            re.IGNORECASE,
        ),
        "Column name matches sensitive health/medical field pattern",
    ),
)

# Value-pattern regex rules (checked deterministically on bounded row sample).
_VALUE_REGEX_RULES: tuple[tuple[SensitiveCategory, re.Pattern[str], str], ...] = (
    (
        SensitiveCategory.DIRECT_IDENTIFIER,
        re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"),
        "Values match email address pattern",
    ),
    (
        SensitiveCategory.DIRECT_IDENTIFIER,
        re.compile(r"^(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}$|^\d{3}-\d{4}$"),
        "Values match phone number pattern",
    ),
    (
        SensitiveCategory.IDENTITY_DOCUMENT,
        re.compile(r"^\d{3}-\d{2}-\d{4}$"),
        "Values match SSN-like identifier pattern",
    ),
    (
        SensitiveCategory.FINANCIAL,
        re.compile(r"^[A-Z]{2}\d{2}[A-Z0-9]{10,30}$"),
        "Values match IBAN-like financial account pattern",
    ),
    (
        SensitiveCategory.FINANCIAL,
        re.compile(r"^(?:\d{4}[-\s]?){3}\d{4}$"),
        "Values match 16-digit payment-card pattern",
    ),
    (
        SensitiveCategory.LOCATION,
        re.compile(r"^\d{5}(?:-\d{4})?$"),
        "Values match US-style postal/ZIP code pattern",
    ),
)


def detect_sensitive_fields(
    dataset_manager: DatasetManager,
    *,
    dataset_id: str,
    version_id: str,
    profile: DatasetProfile,
    settings: PrivacySettings | None = None,
    user_declared_columns: Sequence[str] = (),
) -> tuple[DetectionReport, Mapping[str, tuple[str, ...]]]:
    """Run deterministic D4.1 sensitive detection without duplicating D2 profiling.

    Returns ``(DetectionReport, sensitive_raw_tokens_by_col)``. The raw token map is
    strictly for in-memory D4.5 validation and must NEVER be persisted or logged.
    """
    cfg = settings if settings is not None else PrivacySettings()

    prof_ref = profile.dataset_reference
    if prof_ref.dataset_id != dataset_id or prof_ref.dataset_version != version_id:
        raise PrivacyError(
            make_privacy_error(
                PrivacyErrorCode.DATASET_MISMATCH,
                "DatasetProfile does not match requested dataset_id/version_id for D4 detection",
                category=ErrorCategory.VALIDATION,
                details={
                    "expected": f"{dataset_id}:{version_id}",
                    "profile": f"{prof_ref.dataset_id}:{prof_ref.dataset_version}",
                },
            )
        )

    version_record = dataset_manager.get_version(dataset_id, version_id)
    data_path = dataset_manager.resolve_version_file(
        dataset_id, version_id, verify_integrity=True
    )
    parsing = version_record.parsing

    try:
        raw_text = data_path.read_text(encoding=parsing.encoding)
        read_kwargs: dict[str, object] = {
            "sep": parsing.delimiter,
            "dtype": str,
            "keep_default_na": False,
            "nrows": cfg.value_scan_row_limit,
            "header": 0 if parsing.has_header else None,
        }
        if not parsing.has_header:
            read_kwargs["names"] = list(parsing.column_names)
        sample_df = pd.read_csv(io.StringIO(raw_text), **read_kwargs)
        if parsing.has_header:
            sample_df.columns = list(parsing.column_names)
    except Exception as exc:  # noqa: BLE001
        raise PrivacyError(
            make_privacy_error(
                PrivacyErrorCode.INCOMPLETE_EVIDENCE,
                f"Unable to read dataset version sample for D4 detection: {type(exc).__name__}",
                category=ErrorCategory.PERSISTENCE,
                details={"dataset_id": dataset_id, "version_id": version_id},
            )
        ) from exc

    custom_col_patterns = [
        re.compile(pat, re.IGNORECASE) for pat in cfg.custom_sensitive_column_patterns
    ]
    custom_val_patterns = [re.compile(pat) for pat in cfg.custom_sensitive_value_regexes]

    findings: list[SensitiveFinding] = []
    raw_tokens_by_col: dict[str, tuple[str, ...]] = {}
    scanned_rows = int(len(sample_df))
    declared_set = set(user_declared_columns)

    for col_info in profile.columns:
        col = col_info.column_name
        col_tokens: set[str] = set()

        # 1. User-declared sensitive columns.
        if col in declared_set:
            findings.append(
                SensitiveFinding(
                    column_name=col,
                    category=SensitiveCategory.USER_DEFINED,
                    method=DetectionMethod.USER_DECLARATION,
                    evidence="Column explicitly declared sensitive by user",
                    uncertain=False,
                )
            )

        # 2. Column-name pattern rules & custom column patterns.
        for category, pattern, reason in _COLUMN_NAME_RULES:
            if pattern.search(col):
                findings.append(
                    SensitiveFinding(
                        column_name=col,
                        category=category,
                        method=DetectionMethod.COLUMN_NAME_PATTERN,
                        evidence=reason,
                        uncertain=True,
                        uncertainty_reason=(
                            "Column-name match alone is heuristic without value confirmation"
                        ),
                    )
                )

        for idx, custom_pat in enumerate(custom_col_patterns):
            if custom_pat.search(col):
                findings.append(
                    SensitiveFinding(
                        column_name=col,
                        category=SensitiveCategory.USER_DEFINED,
                        method=DetectionMethod.CUSTOM_RULE,
                        evidence=f"Column name matched configured custom rule #{idx + 1}",
                        uncertain=False,
                    )
                )

        # 3. Value-pattern regex rules on bounded sample (skip purely numeric continuous columns
        # except 16-digit payment/ZIP/custom rules; evaluate string values cleanly).
        raw_series = sample_df[col].astype(str).str.strip()
        non_empty = [
            val
            for val in raw_series.tolist()
            if val and val.lower() not in {"na", "nan", "null", "none"}
        ]
        if non_empty:
            for category, val_re, reason in _VALUE_REGEX_RULES:
                # Avoid false-positive postal-code matches on ordinary 5-digit integer quantities
                # unless column name hints at location or non-numeric formatting (dash) is used.
                if category == SensitiveCategory.LOCATION and not any(
                    hint in col.lower() for hint in ("zip", "postal", "addr", "loc")
                ):
                    matched = [v for v in non_empty if "-" in v and val_re.fullmatch(v)]
                else:
                    matched = [v for v in non_empty if val_re.fullmatch(v)]

                ratio = len(matched) / len(non_empty)
                if len(matched) >= cfg.min_value_matches and (
                    ratio >= cfg.value_match_threshold_ratio
                    or category
                    in {
                        SensitiveCategory.DIRECT_IDENTIFIER,
                        SensitiveCategory.IDENTITY_DOCUMENT,
                    }
                ):
                    is_high_conf = category in {
                        SensitiveCategory.DIRECT_IDENTIFIER,
                        SensitiveCategory.IDENTITY_DOCUMENT,
                        SensitiveCategory.FINANCIAL,
                    }
                    findings.append(
                        SensitiveFinding(
                            column_name=col,
                            category=category,
                            method=DetectionMethod.VALUE_REGEX,
                            evidence=(
                                f"{reason} ({len(matched)}/{len(non_empty)} "
                                "sampled non-missing values)"
                            ),
                            uncertain=not is_high_conf,
                            uncertainty_reason=(
                                None
                                if is_high_conf
                                else "Pattern may match non-sensitive formatted codes"
                            ),
                            high_confidence_value_match=is_high_conf,
                            match_count=len(matched),
                            sampled_rows_checked=len(non_empty),
                        )
                    )
                    col_tokens.update(matched[:50])

            for idx, custom_val_re in enumerate(custom_val_patterns):
                matched = [v for v in non_empty if custom_val_re.search(v)]
                if len(matched) >= cfg.min_value_matches:
                    findings.append(
                        SensitiveFinding(
                            column_name=col,
                            category=SensitiveCategory.USER_DEFINED,
                            method=DetectionMethod.CUSTOM_RULE,
                            evidence=(
                                f"Values matched configured custom regex #{idx + 1} "
                                f"({len(matched)}/{len(non_empty)} sampled)"
                            ),
                            uncertain=False,
                            high_confidence_value_match=True,
                            match_count=len(matched),
                            sampled_rows_checked=len(non_empty),
                        )
                    )
                    col_tokens.update(matched[:50])

        # 4. D2 profile signals (consumed without re-profiling).
        if col_info.is_potential_identifier or (
            col_info.is_high_cardinality and col_info.logical_type == LogicalColumnType.TEXT_LIKE
        ):
            findings.append(
                SensitiveFinding(
                    column_name=col,
                    category=SensitiveCategory.POTENTIAL_IDENTIFIER_SIGNAL,
                    method=DetectionMethod.D2_PROFILE_SIGNAL,
                    evidence=(
                        "D2 flagged column as potential identifier or high-cardinality free text"
                    ),
                    uncertain=True,
                    uncertainty_reason=(
                        "High-cardinality/identifier signal may represent benign keys or "
                        "indirect PII"
                    ),
                )
            )
            if col_info.logical_type in {
                LogicalColumnType.CATEGORICAL,
                LogicalColumnType.TEXT_LIKE,
            }:
                col_tokens.update(v for v in non_empty[:20] if len(v) >= 5)

        if col_tokens:
            raw_tokens_by_col[col] = tuple(sorted(col_tokens))

    limitations = [
        "Detection relies on deterministic name/regex/profile heuristics and does not guarantee "
        "perfect detection or legal compliance.",
        f"Value-pattern scan examined up to {scanned_rows} row(s) per column.",
    ]

    _PRIVACY_LOGGER.info(
        "d4_detection_completed dataset_id=%s version_id=%s scanned_rows=%d findings=%d",
        dataset_id,
        version_id,
        scanned_rows,
        len(findings),
    )

    report = DetectionReport(
        dataset_reference=profile.dataset_reference,
        profile_id=profile.profile_id,
        scanned_rows=scanned_rows,
        findings=tuple(findings),
        limitations=tuple(limitations),
    )
    return report, raw_tokens_by_col
