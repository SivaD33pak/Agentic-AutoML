"""D1 dataset intake, duplicate/version registry, access leases, and deletion lifecycle."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

from agentic_automl.config import ManagedWorkspace, WorkspaceArea
from agentic_automl.contracts import ErrorCategory, utc_now
from agentic_automl.data.parsing import (
    detect_csv_parsing,
    sanitize_filename,
    validate_csv_structure,
)
from agentic_automl.data.schemas import (
    AmbiguityKind,
    DataError,
    DataErrorCode,
    DatasetAccessLease,
    DatasetLifecycleState,
    DatasetRecord,
    DatasetVersionRecord,
    DecisionSource,
    DeletionAckResult,
    DeletionJournalEntry,
    DeletionScope,
    DuplicateResolutionAction,
    DuplicateResolutionChoice,
    ExternalAckStatus,
    IntakeResult,
    LeaseStatus,
    ParsingConfirmation,
    RetentionPolicy,
    RunLivenessState,
    make_data_error,
)
from agentic_automl.data.settings import DataIntakeSettings
from agentic_automl.storage import (
    StorageError,
    atomic_write_bytes,
    cleanup_interrupted_temp_files,
    load_json_state,
    safe_delete_directory,
    save_json_state,
    sha256_bytes,
    validate_managed_path,
    verify_file_integrity,
)

_REGISTRY_FILE = "registry.json"
_LEASES_FILE = "leases.json"
_JOURNAL_FILE = "deletion_journal.json"


class RunLifecycleProvider(Protocol):
    """Authoritative A1 run/process liveness interface consumed for lease reconciliation."""

    def get_run_liveness(self, run_id: str) -> RunLivenessState: ...


class ExecutionTerminator(Protocol):
    """Authoritative P4/A1 execution termination interface for draining blocked runs."""

    def terminate_run(self, run_id: str, *, dataset_id: str, version_id: str) -> bool: ...


class MappingDeletionHandler(Protocol):
    """D4 interface for deleting protected privacy mappings for exact dataset versions."""

    def delete_mappings(
        self, dataset_id: str, version_ids: tuple[str, ...]
    ) -> DeletionAckResult: ...


class HistoryAvailabilityHandler(Protocol):
    """E1 interface for marking exact historical dataset-version references unavailable."""

    def mark_versions_unavailable(
        self, dataset_id: str, version_ids: tuple[str, ...]
    ) -> DeletionAckResult: ...


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class DatasetManager:
    """Authoritative D1 manager for dataset intake, versioning, leases, and deletion."""

    def __init__(
        self,
        workspace: ManagedWorkspace,
        settings: DataIntakeSettings | None = None,
    ) -> None:
        self._workspace = workspace
        self._settings = settings if settings is not None else DataIntakeSettings()
        self._workspace.ensure_area(WorkspaceArea.DATASETS)

    @property
    def workspace(self) -> ManagedWorkspace:
        return self._workspace

    @property
    def settings(self) -> DataIntakeSettings:
        return self._settings

    def _state_path(self, filename: str) -> Path:
        return validate_managed_path(
            self._workspace,
            filename,
            area=WorkspaceArea.DATASETS,
            must_exist=False,
        )

    def _load_registry(self) -> dict[str, DatasetRecord]:
        res = load_json_state(
            self._workspace,
            _REGISTRY_FILE,
            area=WorkspaceArea.DATASETS,
        )
        if not res.ok:
            raise DataError(
                make_data_error(
                    DataErrorCode.INTEGRITY_FAILED,
                    "Failed to load D1 dataset registry safely",
                    category=ErrorCategory.PERSISTENCE,
                    cause=res.error,
                )
            )
        if not res.exists or res.data is None:
            return {}
        if not isinstance(res.data, dict):
            raise DataError(
                make_data_error(
                    DataErrorCode.INTEGRITY_FAILED,
                    "D1 dataset registry root must be a JSON object",
                    category=ErrorCategory.PERSISTENCE,
                )
            )
        return {k: DatasetRecord.model_validate(v) for k, v in res.data.items()}

    def _save_registry(self, registry: dict[str, DatasetRecord]) -> None:
        payload = {k: v.model_dump(mode="json") for k, v in registry.items()}
        outcome = save_json_state(
            self._workspace,
            _REGISTRY_FILE,
            payload,
            area=WorkspaceArea.DATASETS,
        )
        if not outcome.ok:
            raise DataError(
                make_data_error(
                    DataErrorCode.INTEGRITY_FAILED,
                    "Failed to persist D1 dataset registry",
                    category=ErrorCategory.PERSISTENCE,
                    cause=outcome.error,
                )
            )

    def _load_leases(self) -> dict[str, DatasetAccessLease]:
        res = load_json_state(
            self._workspace,
            _LEASES_FILE,
            area=WorkspaceArea.DATASETS,
        )
        if not res.ok:
            raise DataError(
                make_data_error(
                    DataErrorCode.INTEGRITY_FAILED,
                    "Failed to load D1 dataset leases safely",
                    category=ErrorCategory.PERSISTENCE,
                    cause=res.error,
                )
            )
        if not res.exists or res.data is None:
            return {}
        if not isinstance(res.data, dict):
            raise DataError(
                make_data_error(
                    DataErrorCode.INTEGRITY_FAILED,
                    "D1 dataset leases root must be a JSON object",
                    category=ErrorCategory.PERSISTENCE,
                )
            )
        return {k: DatasetAccessLease.model_validate(v) for k, v in res.data.items()}

    def _save_leases(self, leases: dict[str, DatasetAccessLease]) -> None:
        payload = {k: v.model_dump(mode="json") for k, v in leases.items()}
        outcome = save_json_state(
            self._workspace,
            _LEASES_FILE,
            payload,
            area=WorkspaceArea.DATASETS,
        )
        if not outcome.ok:
            raise DataError(
                make_data_error(
                    DataErrorCode.INTEGRITY_FAILED,
                    "Failed to persist D1 dataset leases",
                    category=ErrorCategory.PERSISTENCE,
                    cause=outcome.error,
                )
            )

    def _load_journals(self) -> dict[str, DeletionJournalEntry]:
        res = load_json_state(
            self._workspace,
            _JOURNAL_FILE,
            area=WorkspaceArea.DATASETS,
        )
        if not res.ok:
            raise DataError(
                make_data_error(
                    DataErrorCode.INTEGRITY_FAILED,
                    "Failed to load D1 deletion journal safely",
                    category=ErrorCategory.PERSISTENCE,
                    cause=res.error,
                )
            )
        if not res.exists or res.data is None:
            return {}
        if not isinstance(res.data, dict):
            raise DataError(
                make_data_error(
                    DataErrorCode.INTEGRITY_FAILED,
                    "D1 deletion journal root must be a JSON object",
                    category=ErrorCategory.PERSISTENCE,
                )
            )
        return {k: DeletionJournalEntry.model_validate(v) for k, v in res.data.items()}

    def _save_journals(self, journals: dict[str, DeletionJournalEntry]) -> None:
        payload = {k: v.model_dump(mode="json") for k, v in journals.items()}
        outcome = save_json_state(
            self._workspace,
            _JOURNAL_FILE,
            payload,
            area=WorkspaceArea.DATASETS,
        )
        if not outcome.ok:
            raise DataError(
                make_data_error(
                    DataErrorCode.INTEGRITY_FAILED,
                    "Failed to persist D1 deletion journal",
                    category=ErrorCategory.PERSISTENCE,
                    cause=outcome.error,
                )
            )

    def list_datasets(self) -> tuple[DatasetRecord, ...]:
        """Return all registered dataset records."""
        registry = self._load_registry()
        return tuple(registry.values())

    def get_dataset(self, dataset_id: str) -> DatasetRecord:
        """Fetch a logical dataset record by dataset_id."""
        registry = self._load_registry()
        if dataset_id not in registry:
            raise DataError(
                make_data_error(
                    DataErrorCode.DATASET_NOT_FOUND,
                    f"Dataset '{dataset_id}' was not found",
                    category=ErrorCategory.VALIDATION,
                    details={"dataset_id": dataset_id},
                )
            )
        return registry[dataset_id]

    def get_version(self, dataset_id: str, version_id: str) -> DatasetVersionRecord:
        """Fetch an exact immutable version record belonging to dataset_id."""
        ds = self.get_dataset(dataset_id)
        for ver in ds.versions:
            if ver.version_id == version_id:
                return ver
        raise DataError(
            make_data_error(
                DataErrorCode.VERSION_NOT_FOUND,
                f"Version '{version_id}' was not found under dataset '{dataset_id}'",
                category=ErrorCategory.VALIDATION,
                details={"dataset_id": dataset_id, "version_id": version_id},
            )
        )

    def resolve_version_file(
        self,
        dataset_id: str,
        version_id: str,
        *,
        verify_integrity: bool = True,
    ) -> Path:
        """Resolve an available dataset version file and verify its SHA-256 integrity."""
        ds = self.get_dataset(dataset_id)
        ver = self.get_version(dataset_id, version_id)
        if (
            ds.lifecycle_state != DatasetLifecycleState.AVAILABLE
            or ver.lifecycle_state != DatasetLifecycleState.AVAILABLE
        ):
            raise DataError(
                make_data_error(
                    DataErrorCode.DATASET_UNAVAILABLE,
                    "Dataset version is unavailable due to pending or completed deletion",
                    category=ErrorCategory.VALIDATION,
                    details={
                        "dataset_id": dataset_id,
                        "version_id": version_id,
                        "dataset_state": ds.lifecycle_state.value,
                        "version_state": ver.lifecycle_state.value,
                    },
                )
            )
        rel_in_datasets = f"{dataset_id}/{version_id}/data.csv"
        try:
            path = validate_managed_path(
                self._workspace,
                rel_in_datasets,
                area=WorkspaceArea.DATASETS,
                must_exist=True,
                reject_boundary_root=True,
            )
        except StorageError as exc:
            raise DataError(
                make_data_error(
                    DataErrorCode.FILE_UNAVAILABLE,
                    "Managed dataset version file could not be accessed",
                    category=ErrorCategory.PERSISTENCE,
                    details={"dataset_id": dataset_id, "version_id": version_id},
                    cause=exc.error_info,
                )
            ) from exc

        if verify_integrity:
            check = verify_file_integrity(
                self._workspace,
                rel_in_datasets,
                ver.content_hash,
                expected_size_bytes=ver.size_bytes,
                area=WorkspaceArea.DATASETS,
            )
            if not check.ok:
                raise DataError(
                    make_data_error(
                        DataErrorCode.INTEGRITY_FAILED,
                        "Stored dataset version failed SHA-256 content integrity check",
                        category=ErrorCategory.PERSISTENCE,
                        details={"dataset_id": dataset_id, "version_id": version_id},
                        cause=check.error,
                    )
                )
        return path

    def select_managed_dataset(
        self,
        dataset_id: str,
        *,
        version_id: str | None = None,
    ) -> IntakeResult:
        """Select an already-managed dataset version and verify integrity."""
        ds = self.get_dataset(dataset_id)
        target_ver_id = version_id if version_id is not None else ds.current_version_id
        ver = self.get_version(dataset_id, target_ver_id)
        self.resolve_version_file(dataset_id, target_ver_id, verify_integrity=True)
        return IntakeResult(
            accepted=True,
            needs_confirmation=False,
            dataset_record=ds,
            version_record=ver,
            dataset_reference=ver.to_f3_reference(),
            reused_existing=True,
        )

    def ingest_local_path(
        self,
        local_path: Path | str,
        *,
        dataset_name: str | None = None,
        parsing_confirmation: ParsingConfirmation | None = None,
        duplicate_choice: DuplicateResolutionChoice | None = None,
    ) -> IntakeResult:
        """Ingest a CSV from a supported local path after path, extension, and size checks."""
        try:
            raw = os.fspath(local_path)
        except TypeError as exc:
            raise DataError(
                make_data_error(
                    DataErrorCode.PATH_UNSAFE,
                    f"Invalid dataset path type: {type(local_path).__name__}",
                    category=ErrorCategory.VALIDATION,
                )
            ) from exc

        if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
            raise DataError(
                make_data_error(
                    DataErrorCode.PATH_UNSAFE,
                    "Dataset path must be a non-empty path without NUL bytes",
                    category=ErrorCategory.VALIDATION,
                )
            )

        cleaned = raw.strip()
        if not self._settings.allow_external_local_paths:
            try:
                resolved = validate_managed_path(
                    self._workspace,
                    cleaned,
                    must_exist=False,
                    reject_boundary_root=True,
                )
            except StorageError as exc:
                raise DataError(
                    make_data_error(
                        DataErrorCode.PATH_UNSAFE,
                        "External local dataset paths are disabled by configuration",
                        category=ErrorCategory.VALIDATION,
                        cause=exc.error_info,
                    )
                ) from exc
        else:
            resolved = Path(cleaned).expanduser().resolve(strict=False)

        safe_name = sanitize_filename(
            resolved.name, allowed_extensions=self._settings.allowed_extensions
        )

        if not resolved.exists() or not resolved.is_file():
            raise DataError(
                make_data_error(
                    DataErrorCode.FILE_UNAVAILABLE,
                    "Dataset path does not exist or is not a regular file",
                    category=ErrorCategory.PERSISTENCE,
                    details={"filename": safe_name},
                )
            )

        try:
            size_bytes = resolved.stat().st_size
        except OSError as exc:
            raise DataError(
                make_data_error(
                    DataErrorCode.FILE_UNAVAILABLE,
                    "Unable to inspect dataset file size",
                    category=ErrorCategory.PERSISTENCE,
                    details={"filename": safe_name, "error_type": type(exc).__name__},
                )
            ) from exc

        if size_bytes <= 0:
            raise DataError(
                make_data_error(
                    DataErrorCode.EMPTY_DATASET,
                    "Dataset file is empty",
                    category=ErrorCategory.VALIDATION,
                    details={"filename": safe_name},
                )
            )
        if size_bytes > self._settings.max_file_size_bytes:
            raise DataError(
                make_data_error(
                    DataErrorCode.LIMIT_EXCEEDED,
                    "Dataset file exceeds configured max_file_size_bytes limit",
                    category=ErrorCategory.RESOURCE,
                    details={
                        "size_bytes": size_bytes,
                        "max_file_size_bytes": self._settings.max_file_size_bytes,
                    },
                )
            )

        try:
            raw_bytes = resolved.read_bytes()
        except OSError as exc:
            raise DataError(
                make_data_error(
                    DataErrorCode.FILE_UNAVAILABLE,
                    "Unable to read dataset file bytes",
                    category=ErrorCategory.PERSISTENCE,
                    details={"filename": safe_name, "error_type": type(exc).__name__},
                )
            ) from exc

        return self.ingest_bytes(
            raw_bytes,
            filename=safe_name,
            dataset_name=dataset_name,
            parsing_confirmation=parsing_confirmation,
            duplicate_choice=duplicate_choice,
        )

    def ingest_bytes(
        self,
        raw_bytes: bytes,
        *,
        filename: str,
        dataset_name: str | None = None,
        parsing_confirmation: ParsingConfirmation | None = None,
        duplicate_choice: DuplicateResolutionChoice | None = None,
    ) -> IntakeResult:
        """Validate, detect parsing/duplicates, and persist an immutable CSV dataset version."""
        safe_filename = sanitize_filename(
            filename, allowed_extensions=self._settings.allowed_extensions
        )
        detection = detect_csv_parsing(raw_bytes, settings=self._settings)

        if parsing_confirmation is None and detection.needs_confirmation:
            return IntakeResult(
                accepted=False,
                needs_confirmation=True,
                ambiguities=detection.ambiguities,
                detection=detection,
            )

        if parsing_confirmation is not None:
            encoding = parsing_confirmation.encoding or detection.encoding
            delimiter = parsing_confirmation.delimiter or detection.delimiter
            has_header = (
                parsing_confirmation.has_header
                if parsing_confirmation.has_header is not None
                else detection.has_header
            )
            col_names = parsing_confirmation.column_names
            if col_names is None and not has_header:
                col_names = None
            decision_source = parsing_confirmation.source
            confirmed_ambiguities = detection.ambiguities
        else:
            encoding = detection.encoding
            delimiter = detection.delimiter
            has_header = detection.has_header
            col_names = None if not has_header else detection.column_names
            decision_source = DecisionSource.SYSTEM_DETECTED
            confirmed_ambiguities = ()

        parsing_meta = validate_csv_structure(
            raw_bytes,
            encoding=encoding,
            delimiter=delimiter,
            has_header=has_header,
            column_names=col_names,
            settings=self._settings,
            decision_source=decision_source,
            confirmed_ambiguities=confirmed_ambiguities,
        )

        content_hash = sha256_bytes(raw_bytes).digest
        logical_name = (
            dataset_name.strip()
            if dataset_name is not None and dataset_name.strip()
            else Path(safe_filename).stem
        )

        registry = self._load_registry()

        # 1. Exact content-identity duplicate check across AVAILABLE versions (filename-agnostic).
        exact_match: tuple[DatasetRecord, DatasetVersionRecord] | None = None
        for ds in registry.values():
            if ds.lifecycle_state != DatasetLifecycleState.AVAILABLE:
                continue
            for ver in ds.versions:
                if (
                    ver.lifecycle_state == DatasetLifecycleState.AVAILABLE
                    and ver.content_hash == content_hash
                ):
                    exact_match = (ds, ver)
                    break
            if exact_match is not None:
                break

        if exact_match is not None:
            matched_ds, matched_ver = exact_match
            if duplicate_choice is None:
                return IntakeResult(
                    accepted=False,
                    needs_confirmation=True,
                    ambiguities=(AmbiguityKind.DUPLICATE_REUSE,),
                    detection=detection,
                    matched_dataset_id=matched_ds.dataset_id,
                    matched_version_id=matched_ver.version_id,
                    duplicate_match_kind="exact_content",
                )
            if duplicate_choice.action == DuplicateResolutionAction.REUSE_EXISTING:
                target_ds_id = duplicate_choice.target_dataset_id or matched_ds.dataset_id
                target_ver_id = duplicate_choice.target_version_id or matched_ver.version_id
                return self.select_managed_dataset(target_ds_id, version_id=target_ver_id)

        # 2. Differing content matching an existing logical dataset name.
        name_match: DatasetRecord | None = None
        for ds in registry.values():
            if (
                ds.lifecycle_state == DatasetLifecycleState.AVAILABLE
                and ds.name.lower() == logical_name.lower()
            ):
                name_match = ds
                break

        create_new_version = False
        target_existing_ds: DatasetRecord | None = None
        if (
            duplicate_choice is not None
            and duplicate_choice.action == DuplicateResolutionAction.NEW_VERSION
        ):
            target_id = duplicate_choice.target_dataset_id or (
                name_match.dataset_id if name_match is not None else None
            )
            if target_id is None or target_id not in registry:
                raise DataError(
                    make_data_error(
                        DataErrorCode.DATASET_NOT_FOUND,
                        "Target dataset for NEW_VERSION resolution was not found",
                        category=ErrorCategory.VALIDATION,
                    )
                )
            target_existing_ds = registry[target_id]
            if target_existing_ds.lifecycle_state != DatasetLifecycleState.AVAILABLE:
                raise DataError(
                    make_data_error(
                        DataErrorCode.DATASET_UNAVAILABLE,
                        "Cannot create a new version for a dataset pending or under deletion",
                        category=ErrorCategory.VALIDATION,
                        details={"dataset_id": target_id},
                    )
                )
            create_new_version = True
        elif name_match is not None and (
            duplicate_choice is None
            or duplicate_choice.action != DuplicateResolutionAction.CREATE_SEPARATE
        ):
            return IntakeResult(
                accepted=False,
                needs_confirmation=True,
                ambiguities=(AmbiguityKind.VERSION_OR_SEPARATE,),
                detection=detection,
                matched_dataset_id=name_match.dataset_id,
                matched_version_id=name_match.current_version_id,
                duplicate_match_kind="same_name_different_content",
            )

        now = utc_now()
        if create_new_version and target_existing_ds is not None:
            dataset_id = target_existing_ds.dataset_id
            version_id = f"v{len(target_existing_ds.versions) + 1}"
        else:
            dataset_id = _new_id("ds")
            version_id = "v1"

        rel_in_datasets = f"{dataset_id}/{version_id}/data.csv"
        write_outcome = atomic_write_bytes(
            self._workspace,
            rel_in_datasets,
            raw_bytes,
            area=WorkspaceArea.DATASETS,
            expected_sha256=content_hash,
        )
        if not write_outcome.ok or write_outcome.logical_target is None:
            raise DataError(
                make_data_error(
                    DataErrorCode.INTEGRITY_FAILED,
                    "Failed to store dataset version atomically",
                    category=ErrorCategory.PERSISTENCE,
                    cause=write_outcome.error,
                )
            )

        version_record = DatasetVersionRecord(
            dataset_id=dataset_id,
            version_id=version_id,
            content_hash=content_hash,
            storage_locator=write_outcome.logical_target,
            original_filename=safe_filename,
            size_bytes=len(raw_bytes),
            parsing=parsing_meta,
            lifecycle_state=DatasetLifecycleState.AVAILABLE,
            created_at=now,
        )

        if create_new_version and target_existing_ds is not None:
            dataset_record = target_existing_ds.model_copy(
                update={
                    "current_version_id": version_id,
                    "versions": (*target_existing_ds.versions, version_record),
                    "updated_at": now,
                }
            )
        else:
            dataset_record = DatasetRecord(
                dataset_id=dataset_id,
                name=logical_name,
                retention_policy=RetentionPolicy.KEEP_UNTIL_DELETED,
                lifecycle_state=DatasetLifecycleState.AVAILABLE,
                current_version_id=version_id,
                versions=(version_record,),
                created_at=now,
                updated_at=now,
            )

        registry[dataset_id] = dataset_record
        self._save_registry(registry)

        return IntakeResult(
            accepted=True,
            needs_confirmation=False,
            dataset_record=dataset_record,
            version_record=version_record,
            dataset_reference=version_record.to_f3_reference(),
            detection=detection,
            reused_existing=False,
        )

    # ------------------------------------------------------------------
    # Exact-version access leases & crash reconciliation (D1.5)
    # ------------------------------------------------------------------

    def acquire_lease(
        self,
        dataset_id: str,
        version_id: str,
        *,
        run_id: str,
        holder: str = "P4",
        owner_pid: int | None = None,
        container_name: str | None = None,
    ) -> DatasetAccessLease:
        """Acquire a persisted exact-version lease; blocked once DELETION_PENDING."""
        ds = self.get_dataset(dataset_id)
        ver = self.get_version(dataset_id, version_id)
        if (
            ds.lifecycle_state != DatasetLifecycleState.AVAILABLE
            or ver.lifecycle_state != DatasetLifecycleState.AVAILABLE
        ):
            raise DataError(
                make_data_error(
                    DataErrorCode.LEASE_REJECTED,
                    "Cannot acquire dataset lease when dataset or version is pending deletion",
                    category=ErrorCategory.VALIDATION,
                    details={
                        "dataset_id": dataset_id,
                        "version_id": version_id,
                        "dataset_state": ds.lifecycle_state.value,
                        "version_state": ver.lifecycle_state.value,
                    },
                )
            )
        now = utc_now()
        try:
            lease = DatasetAccessLease(
                lease_id=_new_id("lease"),
                dataset_id=dataset_id,
                version_id=version_id,
                run_id=run_id,
                holder=holder,
                status=LeaseStatus.ACTIVE,
                owner_pid=owner_pid,
                container_name=container_name,
                heartbeat_count=0,
                acquired_at=now,
                last_heartbeat_at=now,
            )
        except ValidationError as exc:
            raise DataError(
                make_data_error(
                    DataErrorCode.LEASE_REJECTED,
                    "Invalid dataset access lease parameters",
                    category=ErrorCategory.VALIDATION,
                    details={"error_type": type(exc).__name__},
                )
            ) from exc

        leases = self._load_leases()
        leases[lease.lease_id] = lease
        self._save_leases(leases)
        return lease

    def renew_lease(self, lease_id: str) -> DatasetAccessLease:
        """Renew heartbeat timestamp on an active persisted dataset access lease."""
        leases = self._load_leases()
        if lease_id not in leases:
            raise DataError(
                make_data_error(
                    DataErrorCode.LEASE_NOT_FOUND,
                    f"Dataset lease '{lease_id}' was not found",
                    category=ErrorCategory.VALIDATION,
                )
            )
        lease = leases[lease_id]
        if lease.status != LeaseStatus.ACTIVE:
            raise DataError(
                make_data_error(
                    DataErrorCode.LEASE_REJECTED,
                    "Cannot renew a lease that is no longer active",
                    category=ErrorCategory.VALIDATION,
                    details={"lease_id": lease_id, "status": lease.status.value},
                )
            )
        updated = lease.model_copy(
            update={
                "last_heartbeat_at": utc_now(),
                "heartbeat_count": lease.heartbeat_count + 1,
            }
        )
        leases[lease_id] = updated
        self._save_leases(leases)
        return updated

    def release_lease(
        self,
        lease_id: str,
        *,
        reason: str = "completed",
    ) -> DatasetAccessLease:
        """Release an active dataset access lease idempotently."""
        leases = self._load_leases()
        if lease_id not in leases:
            raise DataError(
                make_data_error(
                    DataErrorCode.LEASE_NOT_FOUND,
                    f"Dataset lease '{lease_id}' was not found",
                    category=ErrorCategory.VALIDATION,
                )
            )
        lease = leases[lease_id]
        if lease.status != LeaseStatus.ACTIVE:
            return lease
        updated = lease.model_copy(
            update={
                "status": LeaseStatus.RELEASED,
                "released_at": utc_now(),
                "release_reason": reason,
            }
        )
        leases[lease_id] = updated
        self._save_leases(leases)
        return updated

    def list_active_leases(
        self,
        dataset_id: str,
        *,
        version_id: str | None = None,
    ) -> tuple[DatasetAccessLease, ...]:
        """List active leases for a dataset or exact version."""
        leases = self._load_leases()
        return tuple(
            lease
            for lease in leases.values()
            if lease.dataset_id == dataset_id
            and lease.status == LeaseStatus.ACTIVE
            and (version_id is None or lease.version_id == version_id)
        )

    def reconcile_leases(
        self,
        dataset_id: str,
        *,
        liveness_provider: RunLifecycleProvider,
        terminator: ExecutionTerminator | None = None,
        version_id: str | None = None,
    ) -> tuple[DatasetAccessLease, ...]:
        """Reconcile persisted leases against authoritative A1 run/process evidence."""
        leases = self._load_leases()
        changed = False
        reconciled: list[DatasetAccessLease] = []

        for lease_id, lease in list(leases.items()):
            if lease.dataset_id != dataset_id or lease.status != LeaseStatus.ACTIVE:
                continue
            if version_id is not None and lease.version_id != version_id:
                continue
            try:
                state = liveness_provider.get_run_liveness(lease.run_id)
            except Exception:  # noqa: BLE001
                state = RunLivenessState.AMBIGUOUS

            if state in {RunLivenessState.COMPLETED, RunLivenessState.TERMINATED}:
                updated = lease.model_copy(
                    update={
                        "status": LeaseStatus.RECONCILED_TERMINATED,
                        "released_at": utc_now(),
                        "release_reason": f"reconciled_{state.value}",
                    }
                )
                leases[lease_id] = updated
                reconciled.append(updated)
                changed = True
            elif state == RunLivenessState.ACTIVE and terminator is not None:
                try:
                    terminated = bool(
                        terminator.terminate_run(
                            lease.run_id,
                            dataset_id=lease.dataset_id,
                            version_id=lease.version_id,
                        )
                    )
                except Exception:  # noqa: BLE001
                    terminated = False
                if terminated:
                    updated = lease.model_copy(
                        update={
                            "status": LeaseStatus.RECONCILED_TERMINATED,
                            "released_at": utc_now(),
                            "release_reason": "terminated_for_deletion",
                        }
                    )
                    leases[lease_id] = updated
                    reconciled.append(updated)
                    changed = True
                else:
                    reconciled.append(lease)
            else:
                # MISSING or AMBIGUOUS liveness stays active safely; elapsed time never proves
                # termination or staleness on its own.
                reconciled.append(lease)

        if changed:
            self._save_leases(leases)
        return tuple(reconciled)

    def reconcile_all_leases(
        self,
        *,
        liveness_provider: RunLifecycleProvider,
        terminator: ExecutionTerminator | None = None,
    ) -> tuple[DatasetAccessLease, ...]:
        """Reconcile active persisted leases across all datasets after restart."""
        leases = self._load_leases()
        dataset_ids = sorted(
            {lease.dataset_id for lease in leases.values() if lease.status == LeaseStatus.ACTIVE}
        )
        results: list[DatasetAccessLease] = []
        for ds_id in dataset_ids:
            results.extend(
                self.reconcile_leases(
                    ds_id,
                    liveness_provider=liveness_provider,
                    terminator=terminator,
                )
            )
        return tuple(results)

    # ------------------------------------------------------------------
    # Durable deletion journal & coordinated completion (D1.5)
    # ------------------------------------------------------------------

    def list_deletion_journals(self) -> tuple[DeletionJournalEntry, ...]:
        """Return all persisted deletion journal entries."""
        return tuple(self._load_journals().values())

    def get_deletion_journal(self, deletion_id: str) -> DeletionJournalEntry:
        """Retrieve one deletion journal entry by deletion_id."""
        journals = self._load_journals()
        if deletion_id not in journals:
            raise DataError(
                make_data_error(
                    DataErrorCode.DATASET_NOT_FOUND,
                    f"Deletion journal entry '{deletion_id}' was not found",
                    category=ErrorCategory.VALIDATION,
                )
            )
        return journals[deletion_id]

    def request_deletion(
        self,
        dataset_id: str,
        *,
        scope: DeletionScope = DeletionScope.DATASET,
        version_id: str | None = None,
    ) -> DeletionJournalEntry:
        """Initiate explicit version-level or dataset-level deletion and block new leases."""
        registry = self._load_registry()
        if dataset_id not in registry:
            raise DataError(
                make_data_error(
                    DataErrorCode.DATASET_NOT_FOUND,
                    f"Dataset '{dataset_id}' was not found",
                    category=ErrorCategory.VALIDATION,
                    details={"dataset_id": dataset_id},
                )
            )
        ds = registry[dataset_id]

        if scope == DeletionScope.VERSION:
            if not version_id:
                raise DataError(
                    make_data_error(
                        DataErrorCode.VERSION_NOT_FOUND,
                        "version_id is required when scope='version'",
                        category=ErrorCategory.VALIDATION,
                    )
                )
            _ = self.get_version(dataset_id, version_id)
            affected_versions = (version_id,)
        else:
            if version_id is not None:
                raise DataError(
                    make_data_error(
                        DataErrorCode.INVALID_TARGET,
                        "version_id must be omitted when scope='dataset'",
                        category=ErrorCategory.VALIDATION,
                    )
                )
            affected_versions = tuple(ver.version_id for ver in ds.versions)

        journals = self._load_journals()
        for existing in journals.values():
            if (
                existing.dataset_id == dataset_id
                and existing.scope == scope
                and existing.affected_version_ids == affected_versions
            ):
                return existing

        now = utc_now()
        updated_versions = tuple(
            ver.model_copy(update={"lifecycle_state": DatasetLifecycleState.DELETION_PENDING})
            if ver.version_id in affected_versions
            and ver.lifecycle_state == DatasetLifecycleState.AVAILABLE
            else ver
            for ver in ds.versions
        )
        new_ds_state = (
            DatasetLifecycleState.DELETION_PENDING
            if scope == DeletionScope.DATASET
            else ds.lifecycle_state
        )
        registry[dataset_id] = ds.model_copy(
            update={
                "lifecycle_state": new_ds_state,
                "versions": updated_versions,
                "updated_at": now,
            }
        )
        self._save_registry(registry)

        entry = DeletionJournalEntry(
            deletion_id=_new_id("del"),
            dataset_id=dataset_id,
            scope=scope,
            affected_version_ids=affected_versions,
            lifecycle_state=DatasetLifecycleState.DELETION_PENDING,
            original_data_ack=DeletionAckResult(
                domain="D1",
                status=ExternalAckStatus.PENDING,
                affected_version_ids=affected_versions,
            ),
            d4_mapping_ack=DeletionAckResult(
                domain="D4",
                status=ExternalAckStatus.PENDING,
                affected_version_ids=affected_versions,
            ),
            e1_history_ack=DeletionAckResult(
                domain="E1",
                status=ExternalAckStatus.PENDING,
                affected_version_ids=affected_versions,
            ),
            created_at=now,
            updated_at=now,
        )
        journals[entry.deletion_id] = entry
        self._save_journals(journals)
        return entry

    def _delete_original_version_files(
        self,
        dataset_id: str,
        affected_versions: tuple[str, ...],
        scope: DeletionScope,
    ) -> DeletionAckResult:
        """Delete exact affected dataset version files and owned temp/cache dirs."""
        for ver_id in affected_versions:
            ver_dir = f"{dataset_id}/{ver_id}"
            temp_cleanup = cleanup_interrupted_temp_files(
                self._workspace,
                ver_dir,
                area=WorkspaceArea.DATASETS,
                recursive=True,
            )
            if not temp_cleanup.ok:
                return DeletionAckResult(
                    domain="D1",
                    status=ExternalAckStatus.FAILED,
                    affected_version_ids=affected_versions,
                    reason="Failed to clean interrupted temporary staging files",
                )
            dir_cleanup = safe_delete_directory(
                self._workspace,
                ver_dir,
                area=WorkspaceArea.DATASETS,
                missing_ok=True,
            )
            if not dir_cleanup.ok:
                return DeletionAckResult(
                    domain="D1",
                    status=ExternalAckStatus.FAILED,
                    affected_version_ids=affected_versions,
                    reason="Failed to delete stored dataset version directory",
                )
            cache_cleanup = safe_delete_directory(
                self._workspace,
                f"d1/{dataset_id}/{ver_id}",
                area=WorkspaceArea.TEMP,
                missing_ok=True,
            )
            if not cache_cleanup.ok:
                return DeletionAckResult(
                    domain="D1",
                    status=ExternalAckStatus.FAILED,
                    affected_version_ids=affected_versions,
                    reason="Failed to delete D1 temporary/cache directory for version",
                )

            ver_file = (
                self._workspace.area_path(WorkspaceArea.DATASETS)
                / dataset_id
                / ver_id
                / "data.csv"
            )
            if ver_file.exists():
                return DeletionAckResult(
                    domain="D1",
                    status=ExternalAckStatus.FAILED,
                    affected_version_ids=affected_versions,
                    reason="Dataset version file remained on disk after cleanup",
                )

        if scope == DeletionScope.DATASET:
            safe_delete_directory(
                self._workspace,
                dataset_id,
                area=WorkspaceArea.DATASETS,
                missing_ok=True,
            )
            safe_delete_directory(
                self._workspace,
                f"d1/{dataset_id}",
                area=WorkspaceArea.TEMP,
                missing_ok=True,
            )

        return DeletionAckResult(
            domain="D1",
            status=ExternalAckStatus.CONFIRMED,
            affected_version_ids=affected_versions,
        )

    def advance_deletion(
        self,
        deletion_id: str,
        *,
        d4_handler: MappingDeletionHandler,
        e1_handler: HistoryAvailabilityHandler,
        liveness_provider: RunLifecycleProvider | None = None,
        terminator: ExecutionTerminator | None = None,
        force_retry: bool = False,
    ) -> DeletionJournalEntry:
        """Advance a journalled deletion operation idempotently across restart recovery."""
        journals = self._load_journals()
        if deletion_id not in journals:
            raise DataError(
                make_data_error(
                    DataErrorCode.DATASET_NOT_FOUND,
                    f"Deletion journal entry '{deletion_id}' was not found",
                    category=ErrorCategory.VALIDATION,
                )
            )
        entry = journals[deletion_id]
        if entry.is_complete:
            return entry

        if entry.retry_count >= entry.max_retries and not force_retry:
            exhausted_entry = entry.model_copy(
                update={
                    "retry_exhausted": True,
                    "last_error": make_data_error(
                        DataErrorCode.DELETION_BLOCKED,
                        f"Deletion retry budget exhausted ({entry.retry_count}/"
                        f"{entry.max_retries}); remaining steps remain incomplete",
                        category=ErrorCategory.PERSISTENCE,
                        retryable=False,
                        details={
                            "retry_count": entry.retry_count,
                            "max_retries": entry.max_retries,
                        },
                    ),
                    "updated_at": utc_now(),
                }
            )
            journals[deletion_id] = exhausted_entry
            self._save_journals(journals)
            return exhausted_entry

        if liveness_provider is not None:
            self.reconcile_leases(
                entry.dataset_id,
                liveness_provider=liveness_provider,
                terminator=terminator,
            )

        blocking_leases = [
            lease
            for ver_id in entry.affected_version_ids
            for lease in self.list_active_leases(entry.dataset_id, version_id=ver_id)
        ]
        now = utc_now()
        if blocking_leases:
            updated = entry.model_copy(
                update={
                    "lifecycle_state": DatasetLifecycleState.DELETION_PENDING,
                    "last_error": make_data_error(
                        DataErrorCode.DELETION_BLOCKED,
                        "Deletion is waiting for active dataset access leases to drain",
                        category=ErrorCategory.RESOURCE,
                        retryable=True,
                        details={"active_lease_count": len(blocking_leases)},
                    ),
                    "updated_at": now,
                }
            )
            journals[deletion_id] = updated
            self._save_journals(journals)
            return updated

        registry = self._load_registry()
        ds = registry[entry.dataset_id]
        deleting_versions = tuple(
            ver.model_copy(update={"lifecycle_state": DatasetLifecycleState.DELETING})
            if ver.version_id in entry.affected_version_ids
            and ver.lifecycle_state != DatasetLifecycleState.DELETED
            else ver
            for ver in ds.versions
        )
        registry[entry.dataset_id] = ds.model_copy(
            update={
                "lifecycle_state": (
                    DatasetLifecycleState.DELETING
                    if entry.scope == DeletionScope.DATASET
                    else ds.lifecycle_state
                ),
                "versions": deleting_versions,
                "updated_at": now,
            }
        )
        self._save_registry(registry)

        orig_ack = entry.original_data_ack
        if orig_ack.status != ExternalAckStatus.CONFIRMED:
            orig_ack = self._delete_original_version_files(
                entry.dataset_id,
                entry.affected_version_ids,
                entry.scope,
            )

        d4_ack = entry.d4_mapping_ack
        if d4_ack.status != ExternalAckStatus.CONFIRMED:
            try:
                d4_ack = d4_handler.delete_mappings(
                    entry.dataset_id, entry.affected_version_ids
                )
            except Exception as exc:  # noqa: BLE001
                d4_ack = DeletionAckResult(
                    domain="D4",
                    status=ExternalAckStatus.FAILED,
                    affected_version_ids=entry.affected_version_ids,
                    reason=f"D4 handler failed: {type(exc).__name__}",
                )
            if tuple(d4_ack.affected_version_ids) != entry.affected_version_ids:
                d4_ack = DeletionAckResult(
                    domain="D4",
                    status=ExternalAckStatus.FAILED,
                    affected_version_ids=entry.affected_version_ids,
                    reason="D4 acknowledgement version scope mismatch",
                )

        e1_ack = entry.e1_history_ack
        if e1_ack.status != ExternalAckStatus.CONFIRMED:
            try:
                e1_ack = e1_handler.mark_versions_unavailable(
                    entry.dataset_id, entry.affected_version_ids
                )
            except Exception as exc:  # noqa: BLE001
                e1_ack = DeletionAckResult(
                    domain="E1",
                    status=ExternalAckStatus.FAILED,
                    affected_version_ids=entry.affected_version_ids,
                    reason=f"E1 handler failed: {type(exc).__name__}",
                )
            if tuple(e1_ack.affected_version_ids) != entry.affected_version_ids:
                e1_ack = DeletionAckResult(
                    domain="E1",
                    status=ExternalAckStatus.FAILED,
                    affected_version_ids=entry.affected_version_ids,
                    reason="E1 acknowledgement version scope mismatch",
                )

        all_confirmed = (
            orig_ack.status == ExternalAckStatus.CONFIRMED
            and d4_ack.status == ExternalAckStatus.CONFIRMED
            and e1_ack.status == ExternalAckStatus.CONFIRMED
        )
        done_at = utc_now()

        if all_confirmed:
            registry = self._load_registry()
            ds = registry[entry.dataset_id]
            final_versions = tuple(
                ver.model_copy(
                    update={
                        "lifecycle_state": DatasetLifecycleState.DELETED,
                        "deleted_at": done_at,
                    }
                )
                if ver.version_id in entry.affected_version_ids
                else ver
                for ver in ds.versions
            )
            remaining_available = [
                ver.version_id
                for ver in final_versions
                if ver.lifecycle_state == DatasetLifecycleState.AVAILABLE
            ]
            all_deleted = all(
                ver.lifecycle_state == DatasetLifecycleState.DELETED
                for ver in final_versions
            )
            next_current = (
                remaining_available[-1]
                if remaining_available
                else ds.current_version_id
            )
            next_ds_state = (
                DatasetLifecycleState.DELETED
                if entry.scope == DeletionScope.DATASET or all_deleted
                else ds.lifecycle_state
            )
            registry[entry.dataset_id] = ds.model_copy(
                update={
                    "lifecycle_state": next_ds_state,
                    "current_version_id": next_current,
                    "versions": final_versions,
                    "updated_at": done_at,
                    "deleted_at": (
                        done_at
                        if next_ds_state == DatasetLifecycleState.DELETED
                        else ds.deleted_at
                    ),
                }
            )
            self._save_registry(registry)

            updated_entry = entry.model_copy(
                update={
                    "lifecycle_state": DatasetLifecycleState.DELETED,
                    "original_data_ack": orig_ack,
                    "d4_mapping_ack": d4_ack,
                    "e1_history_ack": e1_ack,
                    "retry_exhausted": False,
                    "last_error": None,
                    "warning": (
                        "Dataset version(s) deleted; historical experiment records are preserved, "
                        "but rerun or reproduction is no longer possible."
                    ),
                    "updated_at": done_at,
                    "completed_at": done_at,
                }
            )
        else:
            incomplete_domains = [
                ack.domain
                for ack in (orig_ack, d4_ack, e1_ack)
                if ack.status != ExternalAckStatus.CONFIRMED
            ]
            next_retry_count = entry.retry_count + 1
            exhausted = next_retry_count >= entry.max_retries
            updated_entry = entry.model_copy(
                update={
                    "lifecycle_state": DatasetLifecycleState.DELETING,
                    "original_data_ack": orig_ack,
                    "d4_mapping_ack": d4_ack,
                    "e1_history_ack": e1_ack,
                    "retry_count": next_retry_count,
                    "retry_exhausted": exhausted,
                    "last_error": make_data_error(
                        DataErrorCode.DELETION_BLOCKED,
                        "Deletion remains incomplete pending required confirmations",
                        category=ErrorCategory.PERSISTENCE,
                        retryable=not exhausted,
                        details={
                            "pending_or_failed_domains": incomplete_domains,
                            "retry_exhausted": exhausted,
                        },
                    ),
                    "updated_at": done_at,
                }
            )

        journals[deletion_id] = updated_entry
        self._save_journals(journals)
        return updated_entry

    def resume_pending_deletions(
        self,
        *,
        d4_handler: MappingDeletionHandler,
        e1_handler: HistoryAvailabilityHandler,
        liveness_provider: RunLifecycleProvider | None = None,
        terminator: ExecutionTerminator | None = None,
    ) -> tuple[DeletionJournalEntry, ...]:
        """Idempotently resume all incomplete deletion journal entries after restart."""
        journals = self._load_journals()
        resumed: list[DeletionJournalEntry] = []
        for deletion_id, entry in list(journals.items()):
            if entry.is_complete:
                continue
            resumed.append(
                self.advance_deletion(
                    deletion_id,
                    d4_handler=d4_handler,
                    e1_handler=e1_handler,
                    liveness_provider=liveness_provider,
                    terminator=terminator,
                )
            )
        return tuple(resumed)
