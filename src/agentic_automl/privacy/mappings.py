"""D4.3/D4.5/D1.5 Protected Local Alias Mapping Store & Deletion Handler (XIV-41, XIV-43)."""

from __future__ import annotations

import json

from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import ErrorCategory
from agentic_automl.data import DeletionAckResult, ExternalAckStatus
from agentic_automl.privacy.schemas import (
    PrivacyError,
    PrivacyErrorCode,
    ProtectedAliasMapping,
    ProtectedMappingReference,
    make_privacy_error,
)
from agentic_automl.storage import (
    atomic_write_text,
    ensure_directory,
    safe_delete_directory,
    safe_delete_file,
    to_logical_locator,
    validate_managed_path,
)


class ProtectedMappingStore:
    """Protected local storage for exact dataset-version alias mappings (never sent to LLM)."""

    def __init__(self, workspace: ManagedWorkspace) -> None:
        self._workspace = workspace

    def _rel_path(self, dataset_id: str, version_id: str) -> str:
        return f"privacy/mappings/{dataset_id}/{version_id}.json"

    def _override_rel_path(self, dataset_id: str, version_id: str) -> str:
        return f"privacy/overrides/{dataset_id}/{version_id}.json"

    def save_mapping(self, mapping: ProtectedAliasMapping) -> ProtectedMappingReference:
        """Persist an exact-version protected mapping with owner-only permissions."""
        dir_outcome = ensure_directory(
            self._workspace,
            f"privacy/mappings/{mapping.dataset_id}",
            restricted_permissions=True,
        )
        if not dir_outcome.ok:
            raise PrivacyError(
                make_privacy_error(
                    PrivacyErrorCode.PERSISTENCE_FAILED,
                    "Failed to prepare restricted D4 mapping directory",
                    category=ErrorCategory.PERSISTENCE,
                    cause=dir_outcome.error,
                )
            )

        rel = self._rel_path(mapping.dataset_id, mapping.dataset_version)
        outcome = atomic_write_text(
            self._workspace,
            rel,
            mapping.model_dump_json(indent=2),
            restricted_permissions=True,
        )
        if not outcome.ok or outcome.logical_target is None:
            raise PrivacyError(
                make_privacy_error(
                    PrivacyErrorCode.PERSISTENCE_FAILED,
                    "Failed to persist D4 protected alias mapping",
                    category=ErrorCategory.PERSISTENCE,
                    cause=outcome.error,
                )
            )

        return ProtectedMappingReference(
            mapping_id=mapping.mapping_id,
            dataset_id=mapping.dataset_id,
            dataset_version=mapping.dataset_version,
            storage_locator=outcome.logical_target,
        )

    def get_mapping(self, dataset_id: str, version_id: str) -> ProtectedAliasMapping:
        """Load the protected mapping for an exact dataset version; never guesses/reconstructs."""
        rel = self._rel_path(dataset_id, version_id)
        try:
            path = validate_managed_path(
                self._workspace,
                rel,
                must_exist=True,
                reject_boundary_root=True,
            )
            raw = json.loads(path.read_text(encoding="utf-8"))
            mapping = ProtectedAliasMapping.model_validate(raw)
        except PrivacyError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise PrivacyError(
                make_privacy_error(
                    PrivacyErrorCode.MAPPING_UNAVAILABLE,
                    "Protected alias mapping is unavailable or unreadable for dataset version",
                    category=ErrorCategory.PERSISTENCE,
                    details={
                        "dataset_id": dataset_id,
                        "version_id": version_id,
                        "error_type": type(exc).__name__,
                    },
                )
            ) from exc

        if mapping.dataset_id != dataset_id or mapping.dataset_version != version_id:
            raise PrivacyError(
                make_privacy_error(
                    PrivacyErrorCode.MAPPING_VERSION_MISMATCH,
                    "Stored protected mapping does not match requested dataset/version",
                    category=ErrorCategory.VALIDATION,
                    details={
                        "requested": f"{dataset_id}:{version_id}",
                        "stored": f"{mapping.dataset_id}:{mapping.dataset_version}",
                    },
                )
            )
        return mapping

    def verify_reuse_applicability(
        self,
        *,
        source_dataset_id: str,
        source_version_id: str,
        target_dataset_id: str,
        target_version_id: str,
    ) -> bool:
        """Mappings are bound strictly to exact dataset versions and never silently reused."""
        return (
            source_dataset_id == target_dataset_id
            and source_version_id == target_version_id
        )

    def delete_mappings(
        self, dataset_id: str, version_ids: tuple[str, ...]
    ) -> DeletionAckResult:
        """Delete protected mappings (and overrides) for exact dataset versions (D1.5)."""
        if not version_ids:
            return DeletionAckResult(
                domain="D4",
                status=ExternalAckStatus.FAILED,
                affected_version_ids=("none",),
                reason="No affected version_ids provided to D4 mapping deletion",
            )

        for ver_id in version_ids:
            mapping_rel = self._rel_path(dataset_id, ver_id)
            del_outcome = safe_delete_file(self._workspace, mapping_rel, missing_ok=True)
            if not del_outcome.ok:
                status = (
                    ExternalAckStatus.PENDING
                    if (del_outcome.error is not None and del_outcome.error.retryable)
                    else ExternalAckStatus.FAILED
                )
                return DeletionAckResult(
                    domain="D4",
                    status=status,
                    affected_version_ids=version_ids,
                    reason=f"Failed to delete protected mapping for version '{ver_id}'",
                )

            override_outcome = safe_delete_file(
                self._workspace, self._override_rel_path(dataset_id, ver_id), missing_ok=True
            )
            if not override_outcome.ok:
                status = (
                    ExternalAckStatus.PENDING
                    if (override_outcome.error is not None and override_outcome.error.retryable)
                    else ExternalAckStatus.FAILED
                )
                return DeletionAckResult(
                    domain="D4",
                    status=status,
                    affected_version_ids=version_ids,
                    reason=f"Failed to delete privacy overrides for version '{ver_id}'",
                )

            sanitized_outcome = safe_delete_file(
                self._workspace,
                f"privacy/sanitized/{dataset_id}/{ver_id}.json",
                missing_ok=True,
            )
            if not sanitized_outcome.ok:
                status = (
                    ExternalAckStatus.PENDING
                    if (
                        sanitized_outcome.error is not None
                        and sanitized_outcome.error.retryable
                    )
                    else ExternalAckStatus.FAILED
                )
                return DeletionAckResult(
                    domain="D4",
                    status=status,
                    affected_version_ids=version_ids,
                    reason=f"Failed to delete sanitized context cache for version '{ver_id}'",
                )

            # Verify mapping file is genuinely absent before confirming.
            check_path = validate_managed_path(
                self._workspace,
                mapping_rel,
                must_exist=False,
                reject_boundary_root=True,
            )
            if check_path.exists():
                return DeletionAckResult(
                    domain="D4",
                    status=ExternalAckStatus.FAILED,
                    affected_version_ids=version_ids,
                    reason=f"Protected mapping file remained on disk for version '{ver_id}'",
                )

        # Clean up empty parent mapping dir if all versions were removed.
        mapping_dir = validate_managed_path(
            self._workspace,
            f"privacy/mappings/{dataset_id}",
            must_exist=False,
            reject_boundary_root=True,
        )
        if mapping_dir.is_dir() and not any(mapping_dir.iterdir()):
            safe_delete_directory(
                self._workspace,
                to_logical_locator(self._workspace, mapping_dir),
                missing_ok=True,
                require_empty=True,
            )

        return DeletionAckResult(
            domain="D4",
            status=ExternalAckStatus.CONFIRMED,
            affected_version_ids=version_ids,
        )
