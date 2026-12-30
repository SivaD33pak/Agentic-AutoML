"""D4.2 Three-level Privacy Classification & Auditable User Override Handling (XIV-40)."""

from __future__ import annotations

import json
from collections.abc import Sequence

from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import ErrorCategory, utc_now
from agentic_automl.data import DatasetProfile
from agentic_automl.privacy.schemas import (
    ColumnPrivacyClassification,
    DetectionReport,
    OverrideAction,
    PrivacyClassification,
    PrivacyError,
    PrivacyErrorCode,
    SensitiveFinding,
    UserOverrideRecord,
    UserOverrideRequest,
    make_privacy_error,
)
from agentic_automl.storage import atomic_write_text, validate_managed_path


class PrivacyOverrideStore:
    """Persisted exact-version user privacy override store under workspace/privacy/overrides/."""

    def __init__(self, workspace: ManagedWorkspace) -> None:
        self._workspace = workspace

    def _rel_path(self, dataset_id: str, version_id: str) -> str:
        return f"privacy/overrides/{dataset_id}/{version_id}.json"

    def load_overrides(
        self, dataset_id: str, version_id: str
    ) -> tuple[UserOverrideRecord, ...]:
        """Load persisted overrides for an exact dataset version."""
        path = validate_managed_path(
            self._workspace,
            self._rel_path(dataset_id, version_id),
            must_exist=False,
            reject_boundary_root=True,
        )
        if not path.exists():
            return ()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return tuple(UserOverrideRecord.model_validate(item) for item in raw)
        except Exception as exc:  # noqa: BLE001
            raise PrivacyError(
                make_privacy_error(
                    PrivacyErrorCode.PERSISTENCE_FAILED,
                    "Failed to load persisted D4 user privacy overrides",
                    category=ErrorCategory.PERSISTENCE,
                    details={
                        "dataset_id": dataset_id,
                        "version_id": version_id,
                        "error_type": type(exc).__name__,
                    },
                )
            ) from exc

    def save_overrides(
        self,
        dataset_id: str,
        version_id: str,
        overrides: Sequence[UserOverrideRecord],
    ) -> None:
        """Atomically persist user overrides with owner-only permissions where supported."""
        payload = [rec.model_dump(mode="json") for rec in overrides]
        outcome = atomic_write_text(
            self._workspace,
            self._rel_path(dataset_id, version_id),
            json.dumps(payload, indent=2),
            restricted_permissions=True,
        )
        if not outcome.ok:
            raise PrivacyError(
                make_privacy_error(
                    PrivacyErrorCode.PERSISTENCE_FAILED,
                    "Failed to persist D4 user privacy overrides",
                    category=ErrorCategory.PERSISTENCE,
                    cause=outcome.error,
                )
            )


def classify_and_apply_overrides(
    profile: DatasetProfile,
    detection_report: DetectionReport,
    *,
    target_column: str,
    overrides: Sequence[UserOverrideRequest] = (),
    existing_overrides: Sequence[UserOverrideRecord] = (),
) -> tuple[ColumnPrivacyClassification, ...]:
    """Produce three-level column privacy classifications preserving system vs user provenance."""
    valid_columns = {c.column_name for c in profile.columns}
    findings_by_col: dict[str, list[SensitiveFinding]] = {c: [] for c in valid_columns}
    for finding in detection_report.findings:
        if finding.column_name in findings_by_col:
            findings_by_col[finding.column_name].append(finding)

    # Validate incoming overrides for unknown columns or conflicting actions in same request.
    seen_incoming: dict[str, OverrideAction] = {}
    merged_records: dict[str, UserOverrideRecord] = {
        rec.column_name: rec for rec in existing_overrides if rec.column_name in valid_columns
    }

    for req in overrides:
        if req.column_name not in valid_columns:
            raise PrivacyError(
                make_privacy_error(
                    PrivacyErrorCode.INVALID_OVERRIDE,
                    f"Override targets unknown column '{req.column_name}'",
                    category=ErrorCategory.VALIDATION,
                    details={"column_name": req.column_name},
                )
            )
        prev_action = seen_incoming.get(req.column_name)
        if prev_action is not None and prev_action != req.action:
            raise PrivacyError(
                make_privacy_error(
                    PrivacyErrorCode.INVALID_OVERRIDE,
                    f"Conflicting privacy overrides supplied for column '{req.column_name}'",
                    category=ErrorCategory.VALIDATION,
                    details={"column_name": req.column_name},
                )
            )
        seen_incoming[req.column_name] = req.action
        merged_records[req.column_name] = UserOverrideRecord(
            column_name=req.column_name,
            action=req.action,
            reason=req.reason,
            actor=req.actor,
            recorded_at=utc_now(),
        )

    results: list[ColumnPrivacyClassification] = []
    for col_info in profile.columns:
        col = col_info.column_name
        col_findings = tuple(findings_by_col[col])
        sys_class = (
            PrivacyClassification.POTENTIALLY_SENSITIVE
            if col_findings
            else PrivacyClassification.NO_INDICATOR_DETECTED
        )
        mandatory_value_prot = any(f.high_confidence_value_match for f in col_findings)
        override_rec = merged_records.get(col)

        if override_rec is None:
            effective = sys_class
        elif override_rec.action == OverrideAction.MARK_NON_SENSITIVE:
            effective = PrivacyClassification.NO_INDICATOR_DETECTED
        else:
            effective = PrivacyClassification.USER_CONFIRMED_SENSITIVE

        results.append(
            ColumnPrivacyClassification(
                column_name=col,
                system_classification=sys_class,
                effective_classification=effective,
                findings=col_findings,
                override=override_rec,
                mandatory_value_protection_active=mandatory_value_prot,
                is_target_column=(col == target_column),
            )
        )

    return tuple(results)
