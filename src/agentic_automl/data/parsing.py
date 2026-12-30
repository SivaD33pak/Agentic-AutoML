"""Deterministic CSV intake validation, parsing detection, and structure checks (D1.1/D1.2)."""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Sequence
from pathlib import Path

from agentic_automl.contracts import ErrorCategory
from agentic_automl.data.schemas import (
    AmbiguityKind,
    DataError,
    DataErrorCode,
    DecisionSource,
    ParsingDetectionResult,
    ParsingMetadata,
    make_data_error,
)
from agentic_automl.data.settings import DataIntakeSettings

_NUMERIC_CELL_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_DATE_LIKE_RE = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[T\s]\d{2}:\d{2}(?::\d{2})?)?$")
_BOOL_LITERALS = frozenset({"true", "false"})
_MISSING_LITERALS = frozenset({"", "na", "n/a", "nan", "null", "none"})
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")


def sanitize_filename(
    raw_name: str,
    *,
    allowed_extensions: Sequence[str] = (".csv",),
) -> str:
    """Validate and normalize an untrusted dataset filename without path segments."""
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise DataError(
            make_data_error(
                DataErrorCode.PATH_UNSAFE,
                "Dataset filename must be a non-empty string",
                category=ErrorCategory.VALIDATION,
            )
        )
    cleaned = raw_name.strip()
    if "\x00" in cleaned or _CONTROL_CHARS_RE.search(cleaned):
        raise DataError(
            make_data_error(
                DataErrorCode.PATH_UNSAFE,
                "Dataset filename contains unsafe control characters or NUL bytes",
                category=ErrorCategory.VALIDATION,
            )
        )
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned or ":" in cleaned:
        raise DataError(
            make_data_error(
                DataErrorCode.PATH_UNSAFE,
                "Dataset filename must not contain directory separators, drives, or '..'",
                category=ErrorCategory.VALIDATION,
            )
        )
    suffix = Path(cleaned).suffix.lower()
    normalized_allowed = tuple(ext.lower() for ext in allowed_extensions)
    if suffix not in normalized_allowed:
        raise DataError(
            make_data_error(
                DataErrorCode.UNSUPPORTED_FORMAT,
                f"Unsupported dataset file extension '{suffix or '<none>'}'; "
                f"allowed: {', '.join(normalized_allowed)}",
                category=ErrorCategory.VALIDATION,
                details={"extension": suffix or "none"},
            )
        )
    return cleaned


def _decode_bytes(
    raw_bytes: bytes,
    *,
    encodings: Sequence[str],
) -> tuple[str, str, float, list[str]]:
    """Decode sample or full CSV bytes using configured deterministic encoding precedence."""
    reasons: list[str] = []
    if raw_bytes.startswith(b"\xef\xbb\xbf") and "utf-8-sig" in encodings:
        try:
            text = raw_bytes.decode("utf-8-sig")
            return text, "utf-8-sig", 1.0, reasons
        except UnicodeDecodeError:
            pass

    for enc in encodings:
        if enc == "utf-8-sig":
            continue
        try:
            text = raw_bytes.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
        if enc.lower() == "utf-8":
            return text, "utf-8", 0.95, reasons
        if enc.lower() == "cp1252":
            reasons.append("UTF-8 decode failed; fell back to cp1252")
            return text, "cp1252", 0.65, reasons
        reasons.append(f"UTF-8 decode failed; fell back to {enc}")
        return text, enc, 0.55, reasons

    raise DataError(
        make_data_error(
            DataErrorCode.ENCODING_ERROR,
            "Unable to decode dataset using configured encodings",
            category=ErrorCategory.VALIDATION,
            details={"tried_encodings": list(encodings)},
        )
    )


def _has_unclosed_quote(text: str) -> bool:
    """Detect unbalanced CSV quotes across text (handles EOF unclosed quotes)."""
    in_quote = False
    i = 0
    length = len(text)
    while i < length:
        ch = text[i]
        if ch == '"':
            if in_quote and i + 1 < length and text[i + 1] == '"':
                i += 2
                continue
            in_quote = not in_quote
        i += 1
    return in_quote


def _score_delimiter(sample_text: str, delimiter: str) -> tuple[float, int, list[list[str]]]:
    """Score a candidate delimiter by consistency and multi-column structure."""
    try:
        rows = [
            row
            for row in csv.reader(io.StringIO(sample_text), delimiter=delimiter)
            if row and any(cell != "" for cell in row)
        ]
    except csv.Error:
        return 0.0, 0, []

    if not rows:
        return 0.0, 0, []

    rows = rows[:50]
    first_len = len(rows[0])
    if first_len <= 1:
        # Single-column CSV gets a low baseline score so multi-column delimiters win when valid.
        consistent = all(len(r) == 1 for r in rows)
        return (0.25 if consistent else 0.0), first_len, rows

    matching = sum(1 for r in rows if len(r) == first_len)
    consistency = matching / len(rows)
    if consistency < 1.0:
        return consistency * 0.4, first_len, rows
    bonus = min(0.15, (first_len - 1) * 0.03)
    return min(0.99, 0.85 + bonus), first_len, rows


def _is_scalar_data_literal(cell: str) -> bool:
    cleaned = cell.strip()
    if cleaned.lower() in _MISSING_LITERALS:
        return False
    if cleaned.lower() in _BOOL_LITERALS:
        return True
    return bool(_NUMERIC_CELL_RE.fullmatch(cleaned) or _DATE_LIKE_RE.fullmatch(cleaned))


def _infer_header(
    rows: list[list[str]],
    *,
    confidence_threshold: float,
) -> tuple[bool, float, tuple[str, ...], bool, str | None]:
    """Infer whether row 0 is a header without discarding headerless row 0 data."""
    first = rows[0]
    col_count = len(first)
    temp_names = tuple(f"col_{idx}" for idx in range(col_count))

    first_non_missing = [c.strip() for c in first if c.strip()]
    first_scalar_hits = sum(1 for c in first_non_missing if _is_scalar_data_literal(c))
    if first_non_missing and first_scalar_hits >= max(1, (len(first_non_missing) + 1) // 2):
        # Row 0 looks like actual data (numeric/bool/date); keep row 0 as data and confirm.
        return (
            False,
            0.90,
            temp_names,
            True,
            "First row appears to contain data values rather than column headers",
        )

    if len(rows) == 1:
        cleaned = tuple(c.strip() if c.strip() else f"col_{idx}" for idx, c in enumerate(first))
        return (
            True,
            0.40,
            cleaned,
            True,
            "Only one row sampled; cannot verify header versus data row",
        )

    body_rows = rows[1:]
    body_scalar_ratios: list[float] = []
    for row in body_rows:
        non_empty = [c.strip() for c in row if c.strip()]
        if non_empty:
            hits = sum(1 for c in non_empty if _is_scalar_data_literal(c))
            body_scalar_ratios.append(hits / len(non_empty))

    unique_headers = len({c.strip() for c in first if c.strip()}) == len(first)
    avg_body_scalar = (
        sum(body_scalar_ratios) / len(body_scalar_ratios) if body_scalar_ratios else 0.0
    )
    cleaned_headers = tuple(c.strip() if c.strip() else f"col_{idx}" for idx, c in enumerate(first))

    if unique_headers and avg_body_scalar >= 0.25:
        return True, 0.95, cleaned_headers, False, None

    if not unique_headers:
        return (
            True,
            0.55,
            cleaned_headers,
            True,
            "First row contains duplicate or blank entries; header interpretation is uncertain",
        )

    if confidence_threshold > 0.70:
        return (
            True,
            0.65,
            cleaned_headers,
            True,
            "All sampled columns contain text values; confirm whether first row is a header",
        )
    return True, 0.85, cleaned_headers, False, None


def detect_csv_parsing(
    raw_bytes: bytes,
    *,
    settings: DataIntakeSettings,
) -> ParsingDetectionResult:
    """Detect encoding, delimiter, and header interpretation with ambiguity flags."""
    if not raw_bytes or not raw_bytes.strip():
        raise DataError(
            make_data_error(
                DataErrorCode.EMPTY_DATASET,
                "Dataset file is empty",
                category=ErrorCategory.VALIDATION,
            )
        )
    if len(raw_bytes) > settings.max_file_size_bytes:
        raise DataError(
            make_data_error(
                DataErrorCode.LIMIT_EXCEEDED,
                "Dataset file exceeds configured max_file_size_bytes limit",
                category=ErrorCategory.RESOURCE,
                details={
                    "size_bytes": len(raw_bytes),
                    "max_file_size_bytes": settings.max_file_size_bytes,
                },
            )
        )
    if b"\x00" in raw_bytes[: settings.detection_sample_bytes]:
        raise DataError(
            make_data_error(
                DataErrorCode.MALFORMED_CSV,
                "Dataset contains binary NUL bytes and cannot be parsed as CSV",
                category=ErrorCategory.VALIDATION,
            )
        )

    sample = raw_bytes[: settings.detection_sample_bytes]
    try:
        sample_text, encoding, enc_conf, reasons = _decode_bytes(
            sample, encodings=settings.supported_encodings
        )
    except DataError:
        # Try full buffer if multibyte char split on sample boundary.
        sample_text, encoding, enc_conf, reasons = _decode_bytes(
            raw_bytes, encodings=settings.supported_encodings
        )

    ambiguities: list[AmbiguityKind] = []
    if enc_conf < settings.detection_confidence_threshold:
        ambiguities.append(AmbiguityKind.ENCODING)

    # Avoid splitting in the middle of the last line of a truncated sample.
    if len(raw_bytes) > len(sample) and "\n" in sample_text:
        sample_text = sample_text.rsplit("\n", 1)[0]
    elif len(raw_bytes) <= len(sample) and _has_unclosed_quote(sample_text):
        raise DataError(
            make_data_error(
                DataErrorCode.MALFORMED_CSV,
                "CSV input contains an unclosed quoted field",
                category=ErrorCategory.VALIDATION,
            )
        )

    scored: list[tuple[float, int, str, list[list[str]]]] = []
    for delim in settings.candidate_delimiters:
        score, col_count, rows = _score_delimiter(sample_text, delim)
        scored.append((score, col_count, delim, rows))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)

    best_score, best_cols, best_delim, best_rows = scored[0]
    if not best_rows:
        raise DataError(
            make_data_error(
                DataErrorCode.EMPTY_DATASET,
                "Dataset contains no readable CSV rows",
                category=ErrorCategory.VALIDATION,
            )
        )

    second_score = scored[1][0] if len(scored) > 1 else 0.0
    delim_ambiguous = False
    if best_score < settings.detection_confidence_threshold:
        delim_ambiguous = True
        reasons.append("Delimiter detection confidence is below configured threshold")
    elif best_cols > 1 and (best_score - second_score) < 0.20 and second_score >= 0.75:
        delim_ambiguous = True
        reasons.append("Multiple candidate delimiters produce consistent multi-column rows")
    elif best_cols == 1:
        other_present = any(
            d in sample_text and d != best_delim for d in settings.candidate_delimiters
        )
        if other_present:
            delim_ambiguous = True
            reasons.append("Detected single-column layout despite alternative delimiter characters")

    if delim_ambiguous:
        ambiguities.append(AmbiguityKind.DELIMITER)

    has_header, header_conf, column_names, header_ambiguous, header_reason = _infer_header(
        best_rows,
        confidence_threshold=settings.detection_confidence_threshold,
    )
    if header_reason:
        reasons.append(header_reason)
    if header_ambiguous or header_conf < settings.detection_confidence_threshold:
        ambiguities.append(AmbiguityKind.HEADER)

    data_start = 1 if has_header else 0
    preview_slice = best_rows[data_start : data_start + settings.preview_row_limit]
    preview_rows = tuple(tuple(row) for row in preview_slice)

    return ParsingDetectionResult(
        encoding=encoding,
        encoding_confidence=round(enc_conf, 4),
        delimiter=best_delim,
        delimiter_confidence=round(best_score, 4),
        has_header=has_header,
        header_confidence=round(header_conf, 4),
        column_names=column_names,
        preview_rows=preview_rows,
        needs_confirmation=bool(ambiguities),
        ambiguities=tuple(dict.fromkeys(ambiguities)),
        reasons=tuple(reasons),
    )


def validate_csv_structure(
    raw_bytes: bytes,
    *,
    encoding: str,
    delimiter: str,
    has_header: bool,
    column_names: Sequence[str] | None,
    settings: DataIntakeSettings,
    decision_source: DecisionSource,
    confirmed_ambiguities: tuple[AmbiguityKind, ...] = (),
) -> ParsingMetadata:
    """Perform full-file structural CSV validation and enforce F1-configured limits."""
    if not raw_bytes or not raw_bytes.strip():
        raise DataError(
            make_data_error(
                DataErrorCode.EMPTY_DATASET,
                "Dataset file is empty",
                category=ErrorCategory.VALIDATION,
            )
        )
    if len(raw_bytes) > settings.max_file_size_bytes:
        raise DataError(
            make_data_error(
                DataErrorCode.LIMIT_EXCEEDED,
                "Dataset file exceeds configured max_file_size_bytes limit",
                category=ErrorCategory.RESOURCE,
                details={
                    "size_bytes": len(raw_bytes),
                    "max_file_size_bytes": settings.max_file_size_bytes,
                },
            )
        )
    if b"\x00" in raw_bytes:
        raise DataError(
            make_data_error(
                DataErrorCode.MALFORMED_CSV,
                "Dataset contains binary NUL bytes",
                category=ErrorCategory.VALIDATION,
            )
        )
    if len(delimiter) != 1 or delimiter in {"\n", "\r", '"'}:
        raise DataError(
            make_data_error(
                DataErrorCode.MALFORMED_CSV,
                "CSV delimiter must be a single valid character",
                category=ErrorCategory.VALIDATION,
            )
        )

    try:
        text = raw_bytes.decode(encoding)
    except (UnicodeDecodeError, LookupError) as exc:
        raise DataError(
            make_data_error(
                DataErrorCode.ENCODING_ERROR,
                f"Failed to decode CSV using encoding '{encoding}'",
                category=ErrorCategory.VALIDATION,
                details={"encoding": encoding, "error_type": type(exc).__name__},
            )
        ) from exc

    if _has_unclosed_quote(text):
        raise DataError(
            make_data_error(
                DataErrorCode.MALFORMED_CSV,
                "CSV input contains an unclosed quoted field",
                category=ErrorCategory.VALIDATION,
            )
        )

    rows: list[list[str]] = []
    try:
        reader = csv.reader(io.StringIO(text), delimiter=delimiter)
        for row in reader:
            if len(row) == 0:
                continue
            rows.append(row)
    except csv.Error as exc:
        raise DataError(
            make_data_error(
                DataErrorCode.MALFORMED_CSV,
                "CSV structural parsing failed",
                category=ErrorCategory.VALIDATION,
                details={"error_type": type(exc).__name__},
            )
        ) from exc

    if not rows:
        raise DataError(
            make_data_error(
                DataErrorCode.EMPTY_DATASET,
                "Dataset contains zero rows",
                category=ErrorCategory.VALIDATION,
            )
        )

    if has_header:
        raw_header = rows[0]
        col_count = len(raw_header)
        if col_count == 0:
            raise DataError(
                make_data_error(
                    DataErrorCode.MALFORMED_CSV,
                    "CSV header row contains zero columns",
                    category=ErrorCategory.VALIDATION,
                )
            )
        if col_count > settings.max_columns:
            raise DataError(
                make_data_error(
                    DataErrorCode.LIMIT_EXCEEDED,
                    f"Dataset column count ({col_count}) exceeds max_columns "
                    f"({settings.max_columns})",
                    category=ErrorCategory.RESOURCE,
                    details={"column_count": col_count, "max_columns": settings.max_columns},
                )
            )
        resolved_names = tuple(cell.strip() for cell in raw_header)
        if any(not name for name in resolved_names):
            raise DataError(
                make_data_error(
                    DataErrorCode.MALFORMED_CSV,
                    "CSV header contains blank column names",
                    category=ErrorCategory.VALIDATION,
                )
            )
        if len(set(resolved_names)) != len(resolved_names):
            raise DataError(
                make_data_error(
                    DataErrorCode.MALFORMED_CSV,
                    "CSV header contains duplicate column names",
                    category=ErrorCategory.VALIDATION,
                )
            )
        data_rows = rows[1:]
        if not data_rows:
            raise DataError(
                make_data_error(
                    DataErrorCode.EMPTY_DATASET,
                    "CSV header is present but contains zero data rows",
                    category=ErrorCategory.VALIDATION,
                )
            )
    else:
        data_rows = rows
        col_count = len(data_rows[0])
        if col_count > settings.max_columns:
            raise DataError(
                make_data_error(
                    DataErrorCode.LIMIT_EXCEEDED,
                    f"Dataset column count ({col_count}) exceeds max_columns "
                    f"({settings.max_columns})",
                    category=ErrorCategory.RESOURCE,
                    details={"column_count": col_count, "max_columns": settings.max_columns},
                )
            )
        if column_names is not None:
            if len(column_names) != col_count or any(not c.strip() for c in column_names):
                raise DataError(
                    make_data_error(
                        DataErrorCode.MALFORMED_CSV,
                        "Provided column_names do not match detected CSV column count",
                        category=ErrorCategory.VALIDATION,
                        details={"expected_columns": col_count, "provided": len(column_names)},
                    )
                )
            resolved_names = tuple(c.strip() for c in column_names)
        else:
            resolved_names = tuple(f"col_{idx}" for idx in range(col_count))

    for row_idx, data_row in enumerate(data_rows, start=1):
        if len(data_row) != col_count:
            raise DataError(
                make_data_error(
                    DataErrorCode.MALFORMED_CSV,
                    f"Malformed CSV row {row_idx}: expected {col_count} columns, "
                    f"found {len(data_row)}",
                    category=ErrorCategory.VALIDATION,
                    details={
                        "row_index": row_idx,
                        "expected_columns": col_count,
                        "actual_columns": len(data_row),
                    },
                )
            )

    row_count = len(data_rows)
    if row_count > settings.max_rows:
        raise DataError(
            make_data_error(
                DataErrorCode.LIMIT_EXCEEDED,
                f"Dataset row count ({row_count}) exceeds max_rows ({settings.max_rows})",
                category=ErrorCategory.RESOURCE,
                details={"row_count": row_count, "max_rows": settings.max_rows},
            )
        )

    return ParsingMetadata(
        encoding=encoding,
        delimiter=delimiter,
        has_header=has_header,
        column_names=resolved_names,
        row_count=row_count,
        column_count=col_count,
        decision_source=decision_source,
        confirmed_ambiguities=confirmed_ambiguities,
    )
