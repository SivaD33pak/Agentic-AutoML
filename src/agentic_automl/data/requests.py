"""Objective capture, target confirmation, and F3 normalized request mapping (D1.4)."""

from __future__ import annotations

import re
from collections.abc import Sequence

from agentic_automl.contracts import ErrorCategory
from agentic_automl.data.schemas import (
    AmbiguityKind,
    ConfirmationProvenance,
    DataError,
    DataErrorCode,
    DatasetLifecycleState,
    DatasetVersionRecord,
    DecisionSource,
    NormalizedUserRequest,
    ResourcePreferences,
    SupportedTaskHint,
    TargetSuggestion,
    make_data_error,
)

_UNSUPPORTED_RE = re.compile(
    r"\b(?:cluster(?:ing)?|unsupervised|k-?means|dbscan|anomaly\s+detection|"
    r"dimensionality\s+reduction|pca|topic\s+model(?:ing)?|association\s+rules?|"
    r"recommend(?:er|ation)|reinforcement\s+learning|forecast(?:ing)?|time[\s-]series)\b",
    re.IGNORECASE,
)
_CLASSIFICATION_RE = re.compile(
    r"\b(?:classif(?:y|ication)|binary|multiclass|churn|fraud|spam|predict\s+category|"
    r"label|f1|accuracy|roc[\s_-]?auc|precision|recall|log[\s_-]?loss)\b",
    re.IGNORECASE,
)
_REGRESSION_RE = re.compile(
    r"\b(?:regress(?:ion)?|continuous|price|revenue|sales|salary|cost|amount|score|"
    r"rmse|mae|mse|r2|r-squared)\b",
    re.IGNORECASE,
)


def detect_objective_task_hint(
    objective_original: str,
) -> tuple[SupportedTaskHint, tuple[str, ...]]:
    """Deterministically detect classification/regression/unsupported cues in an objective."""
    if not isinstance(objective_original, str) or not objective_original.strip():
        return SupportedTaskHint.UNSPECIFIED, ("Objective text is empty",)

    unsupported_hits = _UNSUPPORTED_RE.findall(objective_original)
    if unsupported_hits:
        return (
            SupportedTaskHint.UNSUPPORTED,
            tuple(f"Unsupported objective cue detected: {hit}" for hit in unsupported_hits[:3]),
        )

    cls_hits = _CLASSIFICATION_RE.findall(objective_original)
    reg_hits = _REGRESSION_RE.findall(objective_original)
    if cls_hits and reg_hits:
        return (
            SupportedTaskHint.UNSPECIFIED,
            ("Objective contains both classification and regression cues",),
        )
    if cls_hits:
        return (
            SupportedTaskHint.CLASSIFICATION,
            tuple(f"Classification cue detected: {hit}" for hit in cls_hits[:3]),
        )
    if reg_hits:
        return (
            SupportedTaskHint.REGRESSION,
            tuple(f"Regression cue detected: {hit}" for hit in reg_hits[:3]),
        )
    return (
        SupportedTaskHint.UNSPECIFIED,
        ("Objective did not clearly specify classification or regression",),
    )


def build_normalized_request(
    *,
    request_id: str,
    version_record: DatasetVersionRecord,
    objective_original: str,
    target_column: str | None = None,
    target_confirmed_by_user: bool = False,
    task_hint_override: SupportedTaskHint | None = None,
    target_suggestions: Sequence[TargetSuggestion] = (),
    metric_preference: str | None = None,
    resource_preferences: ResourcePreferences | None = None,
) -> NormalizedUserRequest:
    """Capture user objective & confirmed target into a validated NormalizedUserRequest."""
    if not isinstance(objective_original, str) or not objective_original.strip():
        raise DataError(
            make_data_error(
                DataErrorCode.UNSUPPORTED_OBJECTIVE,
                "User ML objective must be a non-empty string",
                category=ErrorCategory.VALIDATION,
            )
        )

    if version_record.lifecycle_state != DatasetLifecycleState.AVAILABLE:
        raise DataError(
            make_data_error(
                DataErrorCode.DATASET_UNAVAILABLE,
                "Selected dataset version is not available for new ML runs",
                category=ErrorCategory.VALIDATION,
                details={
                    "dataset_id": version_record.dataset_id,
                    "version_id": version_record.version_id,
                    "lifecycle_state": version_record.lifecycle_state.value,
                },
            )
        )

    detected_hint, reasons = detect_objective_task_hint(objective_original)
    if detected_hint == SupportedTaskHint.UNSUPPORTED:
        raise DataError(
            make_data_error(
                DataErrorCode.UNSUPPORTED_OBJECTIVE,
                "Objective appears to request an unsupported task; MVP supports only "
                "supervised classification and regression",
                category=ErrorCategory.VALIDATION,
                details={"reasons": list(reasons)},
            )
        )

    if target_column is None or not target_confirmed_by_user:
        suggested = [s.column_name for s in target_suggestions]
        raise DataError(
            make_data_error(
                DataErrorCode.TARGET_REQUIRED,
                "A user-confirmed target column is required for supervised classification "
                "and regression",
                category=ErrorCategory.VALIDATION,
                details={
                    "ambiguity": AmbiguityKind.TARGET_SELECTION.value,
                    "suggested_columns": suggested,
                    "available_columns": list(version_record.parsing.column_names),
                },
            )
        )

    if target_column not in version_record.parsing.column_names:
        raise DataError(
            make_data_error(
                DataErrorCode.INVALID_TARGET,
                f"Confirmed target column '{target_column}' was not found in dataset columns",
                category=ErrorCategory.VALIDATION,
                details={
                    "target_column": target_column,
                    "dataset_id": version_record.dataset_id,
                    "version_id": version_record.version_id,
                },
            )
        )

    confirmations: list[ConfirmationProvenance] = [
        ConfirmationProvenance(
            field_name="target_column",
            source=DecisionSource.USER_CONFIRMED,
            note="Confirmed by user for supervised training",
        )
    ]

    if task_hint_override is not None:
        if task_hint_override not in {
            SupportedTaskHint.CLASSIFICATION,
            SupportedTaskHint.REGRESSION,
        }:
            raise DataError(
                make_data_error(
                    DataErrorCode.UNSUPPORTED_OBJECTIVE,
                    "task_hint_override must be 'classification' or 'regression'",
                    category=ErrorCategory.VALIDATION,
                )
            )
        resolved_hint = task_hint_override
        confirmations.append(
            ConfirmationProvenance(
                field_name="task_hint",
                source=DecisionSource.EXPLICIT_USER,
                note="Task type explicitly confirmed by user",
            )
        )
    elif detected_hint in {SupportedTaskHint.CLASSIFICATION, SupportedTaskHint.REGRESSION}:
        resolved_hint = detected_hint
        confirmations.append(
            ConfirmationProvenance(
                field_name="task_hint",
                source=DecisionSource.SYSTEM_DETECTED,
                note="; ".join(reasons),
            )
        )
    else:
        raise DataError(
            make_data_error(
                DataErrorCode.CONFIRMATION_REQUIRED,
                "Objective task type is ambiguous or unspecified; confirm classification "
                "or regression",
                category=ErrorCategory.VALIDATION,
                details={
                    "ambiguity": AmbiguityKind.OBJECTIVE_INTENT.value,
                    "reasons": list(reasons),
                },
            )
        )

    if metric_preference is not None:
        confirmations.append(
            ConfirmationProvenance(
                field_name="metric_preference",
                source=DecisionSource.EXPLICIT_USER,
            )
        )
    if resource_preferences is not None:
        confirmations.append(
            ConfirmationProvenance(
                field_name="resource_preferences",
                source=DecisionSource.EXPLICIT_USER,
            )
        )

    return NormalizedUserRequest(
        request_id=request_id,
        dataset_reference=version_record.to_f3_reference(),
        objective_original=objective_original,
        task_hint=resolved_hint,
        target_column=target_column,
        target_confirmation_source=DecisionSource.USER_CONFIRMED,
        metric_preference=metric_preference,
        resource_preferences=resource_preferences,
        parsing=version_record.parsing,
        confirmations=tuple(confirmations),
    )
