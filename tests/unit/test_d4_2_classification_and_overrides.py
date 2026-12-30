"""Tests for D4.2 — Three-level privacy classification and user overrides (XIV-40)."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import DatasetManager, DatasetProfiler
from agentic_automl.privacy import (
    OverrideAction,
    PrivacyClassification,
    PrivacyError,
    PrivacyErrorCode,
    PrivacyOverrideStore,
    UserOverrideRequest,
    classify_and_apply_overrides,
    detect_sensitive_fields,
)


@pytest.mark.unit
def test_classification_overrides_preserve_provenance_and_reject_conflicts(
    isolated_workspace: ManagedWorkspace,
    synthetic_pii_csv: Path,
) -> None:
    manager = DatasetManager(isolated_workspace)
    ver = manager.ingest_local_path(synthetic_pii_csv).version_record
    assert ver is not None
    prof = DatasetProfiler().profile_dataset(
        manager, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="approved"
    )
    report, _ = detect_sensitive_fields(
        manager, dataset_id=ver.dataset_id, version_id=ver.version_id, profile=prof
    )

    classifications = classify_and_apply_overrides(
        prof,
        report,
        target_column="approved",
        overrides=(
            UserOverrideRequest(
                column_name="phone",
                action=OverrideAction.MARK_NON_SENSITIVE,
                reason="Synthetic test placeholder",
            ),
            UserOverrideRequest(
                column_name="score",
                action=OverrideAction.DECLARE_SENSITIVE,
                reason="Proprietary risk score",
            ),
            UserOverrideRequest(
                column_name="email",
                action=OverrideAction.CONFIRM_SENSITIVE,
            ),
        ),
    )
    by_col = {c.column_name: c for c in classifications}

    # System finding stays POTENTIALLY_SENSITIVE even when user overrides to non-sensitive.
    assert by_col["phone"].system_classification == PrivacyClassification.POTENTIALLY_SENSITIVE
    assert by_col["phone"].effective_classification == PrivacyClassification.NO_INDICATOR_DETECTED
    # Mandatory value protection stays active when direct PII regex matched!
    assert by_col["phone"].mandatory_value_protection_active is True

    # User-declared sensitive column retains system=NO_INDICATOR_DETECTED & USER_CONFIRMED.
    assert by_col["score"].system_classification == PrivacyClassification.NO_INDICATOR_DETECTED
    assert (
        by_col["score"].effective_classification
        == PrivacyClassification.USER_CONFIRMED_SENSITIVE
    )
    assert (
        by_col["email"].effective_classification
        == PrivacyClassification.USER_CONFIRMED_SENSITIVE
    )

    # Persist & reload overrides cleanly.
    store = PrivacyOverrideStore(isolated_workspace)
    recs = [c.override for c in classifications if c.override is not None]
    store.save_overrides(ver.dataset_id, ver.version_id, recs)
    reloaded = store.load_overrides(ver.dataset_id, ver.version_id)
    assert len(reloaded) == 3

    # Reject conflicting overrides or unknown column.
    with pytest.raises(PrivacyError) as exc_conflict:
        classify_and_apply_overrides(
            prof,
            report,
            target_column="approved",
            overrides=(
                UserOverrideRequest(column_name="score", action=OverrideAction.DECLARE_SENSITIVE),
                UserOverrideRequest(column_name="score", action=OverrideAction.MARK_NON_SENSITIVE),
            ),
        )
    assert exc_conflict.value.error_info.code == PrivacyErrorCode.INVALID_OVERRIDE.value

    with pytest.raises(PrivacyError) as exc_unknown:
        classify_and_apply_overrides(
            prof,
            report,
            target_column="approved",
            overrides=(
                UserOverrideRequest(column_name="ghost", action=OverrideAction.DECLARE_SENSITIVE),
            ),
        )
    assert exc_unknown.value.error_info.code == PrivacyErrorCode.INVALID_OVERRIDE.value
