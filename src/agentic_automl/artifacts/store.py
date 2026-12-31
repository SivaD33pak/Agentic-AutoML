"""S3.2 — Shared local artifact store with identity, versioning, and atomic staging."""

from __future__ import annotations

import os
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agentic_automl.artifacts.errors import (
    ArtifactError,
    ArtifactErrorCode,
    make_artifact_error,
)
from agentic_automl.artifacts.packager import PreparedArtifactPackage
from agentic_automl.artifacts.schemas import (
    ArtifactLifecycleState,
    ArtifactManifest,
    ArtifactVerificationReport,
)
from agentic_automl.config import ManagedWorkspace, WorkspaceArea
from agentic_automl.contracts import (
    ArtifactKind,
    ArtifactReference,
    ChecksumInfo,
    ErrorCategory,
    UtcDatetime,
    utc_now,
)
from agentic_automl.storage import (
    StorageError,
    atomic_write_bytes,
    atomic_write_text,
    ensure_directory,
    load_json_state,
    safe_delete_directory,
    save_json_state,
    to_logical_locator,
    validate_managed_path,
)

_INDEX_REL_PATH = "index.json"


class StoredArtifactIndexEntry(BaseModel):
    """Persisted S3 index entry referencing one logical artifact unit (no host paths)."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    artifact_id: str
    artifact_version: str
    run_id: str
    experiment_id: str
    candidate_id: str
    model_family: str
    estimator_id: str
    unit_rel_dir: str
    pipeline_logical_locator: str
    manifest_logical_locator: str
    requirements_logical_locator: str
    verification_logical_locator: str
    checksum_sha256: str
    pipeline_size_bytes: int = Field(ge=1)
    lifecycle_state: ArtifactLifecycleState = ArtifactLifecycleState.UNVERIFIED
    created_at: UtcDatetime = Field(default_factory=utc_now)
    updated_at: UtcDatetime = Field(default_factory=utc_now)


@dataclass(frozen=True)
class TrustedUnitPaths:
    """Internal workspace-confined file paths resolved strictly inside S3 store."""

    entry: StoredArtifactIndexEntry
    unit_dir: Path
    pipeline_path: Path
    manifest_path: Path
    requirements_path: Path
    verification_path: Path


class SharedArtifactStore:
    """S3.2 shared local artifact store; E1 references the exact same binary via locator."""

    def __init__(self, workspace: ManagedWorkspace) -> None:
        self._workspace = workspace
        self._workspace.ensure_area(WorkspaceArea.ARTIFACTS)
        self._lock = threading.RLock()

    @property
    def workspace(self) -> ManagedWorkspace:
        return self._workspace

    def _load_index(self) -> dict[str, Any]:
        res = load_json_state(
            self._workspace,
            _INDEX_REL_PATH,
            area=WorkspaceArea.ARTIFACTS,
        )
        if not res.ok:
            raise ArtifactError(
                make_artifact_error(
                    ArtifactErrorCode.STORAGE_FAILED,
                    "Failed to read S3 artifact index",
                    category=ErrorCategory.PERSISTENCE,
                    cause=res.error,
                )
            )
        if not res.exists or not isinstance(res.data, dict):
            return {"schema_version": 1, "by_artifact_id": {}, "by_run_id": {}}
        data = dict(res.data)
        data.setdefault("schema_version", 1)
        data.setdefault("by_artifact_id", {})
        data.setdefault("by_run_id", {})
        return data

    def _save_index(self, index: dict[str, Any]) -> None:
        outcome = save_json_state(
            self._workspace,
            _INDEX_REL_PATH,
            index,
            area=WorkspaceArea.ARTIFACTS,
        )
        if not outcome.ok:
            raise ArtifactError(
                make_artifact_error(
                    ArtifactErrorCode.STORAGE_FAILED,
                    "Failed to persist S3 artifact index",
                    category=ErrorCategory.PERSISTENCE,
                    cause=outcome.error,
                )
            )

    @staticmethod
    def _version_dir_segment(version: str) -> str:
        cleaned = version.strip().lstrip("vV")
        return f"v{cleaned}"

    def next_version_for_run(self, run_id: str) -> str:
        """Compute next explicit major version string ('1.0', '2.0', ...) for a run."""
        with self._lock:
            idx = self._load_index()
            art_ids = idx["by_run_id"].get(run_id, [])
            max_major = 0
            for aid in art_ids:
                raw_entry = idx["by_artifact_id"].get(aid)
                if isinstance(raw_entry, dict):
                    ver = str(raw_entry.get("artifact_version", "0.0"))
                    try:
                        major = int(ver.split(".", 1)[0])
                        if major > max_major:
                            max_major = major
                    except ValueError:
                        continue
            return f"{max_major + 1}.0"

    def write_package(self, package: PreparedArtifactPackage) -> StoredArtifactIndexEntry:
        """Atomically stage and commit one artifact unit; never silently overwrite existing."""
        manifest = package.manifest
        ver_seg = self._version_dir_segment(manifest.artifact_version)
        run_model_rel = f"runs/{manifest.run_id}/final_model"
        unit_rel = f"{run_model_rel}/{ver_seg}"
        staging_rel = f"{run_model_rel}/.staging_{uuid.uuid4().hex[:10]}"

        with self._lock:
            index = self._load_index()
            if manifest.artifact_id in index["by_artifact_id"]:
                raise ArtifactError(
                    make_artifact_error(
                        ArtifactErrorCode.VERSION_CONFLICT,
                        f"Artifact ID '{manifest.artifact_id}' already exists; overwrite refused",
                        category=ErrorCategory.VALIDATION,
                        details={"artifact_id": manifest.artifact_id},
                    )
                )

            try:
                final_dir = validate_managed_path(
                    self._workspace,
                    unit_rel,
                    area=WorkspaceArea.ARTIFACTS,
                    must_exist=False,
                    allow_symlinks=False,
                    reject_boundary_root=True,
                )
            except StorageError as exc:
                raise ArtifactError(
                    make_artifact_error(
                        ArtifactErrorCode.PATH_UNSAFE,
                        "Artifact target path failed workspace confinement checks",
                        category=ErrorCategory.VALIDATION,
                        cause=exc.error_info,
                    )
                ) from exc

            if final_dir.exists():
                raise ArtifactError(
                    make_artifact_error(
                        ArtifactErrorCode.VERSION_CONFLICT,
                        f"Artifact version '{manifest.artifact_version}' already exists for run "
                        f"'{manifest.run_id}'",
                        category=ErrorCategory.VALIDATION,
                        details={"run_id": manifest.run_id, "version": manifest.artifact_version},
                    )
                )

            dir_out = ensure_directory(
                self._workspace,
                staging_rel,
                area=WorkspaceArea.ARTIFACTS,
            )
            if not dir_out.ok:
                raise ArtifactError(
                    make_artifact_error(
                        ArtifactErrorCode.STORAGE_FAILED,
                        "Failed to create artifact staging directory",
                        category=ErrorCategory.PERSISTENCE,
                        cause=dir_out.error,
                    )
                )

            committed = False
            try:
                p_out = atomic_write_bytes(
                    self._workspace,
                    f"{staging_rel}/{manifest.pipeline_filename}",
                    package.pipeline_bytes,
                    area=WorkspaceArea.ARTIFACTS,
                    expected_sha256=manifest.pipeline_checksum,
                )
                m_out = atomic_write_text(
                    self._workspace,
                    f"{staging_rel}/manifest.json",
                    manifest.model_dump_json(indent=2),
                    area=WorkspaceArea.ARTIFACTS,
                )
                r_out = atomic_write_text(
                    self._workspace,
                    f"{staging_rel}/{manifest.requirements_filename}",
                    package.requirements_text,
                    area=WorkspaceArea.ARTIFACTS,
                )
                if not (p_out.ok and m_out.ok and r_out.ok):
                    raise ArtifactError(
                        make_artifact_error(
                            ArtifactErrorCode.STORAGE_FAILED,
                            "Atomic write of artifact package files failed",
                            category=ErrorCategory.PERSISTENCE,
                        )
                    )

                staging_dir = validate_managed_path(
                    self._workspace,
                    staging_rel,
                    area=WorkspaceArea.ARTIFACTS,
                    must_exist=True,
                    allow_symlinks=False,
                    reject_boundary_root=True,
                )
                if final_dir.exists():
                    raise ArtifactError(
                        make_artifact_error(
                            ArtifactErrorCode.VERSION_CONFLICT,
                            "Concurrent artifact version conflict detected during commit",
                            category=ErrorCategory.VALIDATION,
                        )
                    )
                os.rename(staging_dir, final_dir)
                committed = True
            except ArtifactError:
                raise
            except OSError as exc:
                raise ArtifactError(
                    make_artifact_error(
                        ArtifactErrorCode.VERSION_CONFLICT
                        if isinstance(exc, FileExistsError)
                        else ArtifactErrorCode.STORAGE_FAILED,
                        f"Failed to commit artifact directory: {type(exc).__name__}",
                        category=ErrorCategory.PERSISTENCE,
                    )
                ) from exc
            finally:
                if not committed:
                    safe_delete_directory(
                        self._workspace,
                        staging_rel,
                        area=WorkspaceArea.ARTIFACTS,
                        missing_ok=True,
                    )

            pipeline_locator = to_logical_locator(
                self._workspace, final_dir / manifest.pipeline_filename
            )
            manifest_locator = to_logical_locator(self._workspace, final_dir / "manifest.json")
            req_locator = to_logical_locator(
                self._workspace, final_dir / manifest.requirements_filename
            )
            ver_locator = to_logical_locator(self._workspace, final_dir / "verification.json")
            unit_locator = to_logical_locator(self._workspace, final_dir)

            entry = StoredArtifactIndexEntry(
                artifact_id=manifest.artifact_id,
                artifact_version=manifest.artifact_version,
                run_id=manifest.run_id,
                experiment_id=manifest.experiment_id,
                candidate_id=manifest.candidate_id,
                model_family=manifest.model_family,
                estimator_id=manifest.estimator_id,
                unit_rel_dir=unit_rel,
                pipeline_logical_locator=pipeline_locator,
                manifest_logical_locator=manifest_locator,
                requirements_logical_locator=req_locator,
                verification_logical_locator=ver_locator,
                checksum_sha256=manifest.pipeline_checksum.digest,
                pipeline_size_bytes=manifest.pipeline_size_bytes,
                lifecycle_state=ArtifactLifecycleState.UNVERIFIED,
            )
            index["by_artifact_id"][manifest.artifact_id] = entry.model_dump(mode="json")
            run_list = list(index["by_run_id"].get(manifest.run_id, []))
            if manifest.artifact_id not in run_list:
                run_list.append(manifest.artifact_id)
            index["by_run_id"][manifest.run_id] = run_list
            self._save_index(index)
            _ = unit_locator
            return entry

    def update_verification_state(
        self,
        artifact_id: str,
        *,
        report: ArtifactVerificationReport,
    ) -> StoredArtifactIndexEntry:
        """Persist verification.json and update authoritative S3 lifecycle state."""
        with self._lock:
            entry = self.lookup_by_artifact_id(artifact_id)
            ver_out = atomic_write_text(
                self._workspace,
                f"{entry.unit_rel_dir}/verification.json",
                report.model_dump_json(indent=2),
                area=WorkspaceArea.ARTIFACTS,
            )
            if not ver_out.ok:
                raise ArtifactError(
                    make_artifact_error(
                        ArtifactErrorCode.STORAGE_FAILED,
                        "Failed to persist verification report",
                        category=ErrorCategory.PERSISTENCE,
                        cause=ver_out.error,
                    )
                )
            index = self._load_index()
            updated = entry.model_copy(
                update={
                    "lifecycle_state": report.lifecycle_state,
                    "updated_at": utc_now(),
                }
            )
            index["by_artifact_id"][artifact_id] = updated.model_dump(mode="json")
            self._save_index(index)
            return updated

    def lookup_by_artifact_id(self, artifact_id: str) -> StoredArtifactIndexEntry:
        with self._lock:
            index = self._load_index()
            raw = index["by_artifact_id"].get(artifact_id)
            if not isinstance(raw, dict):
                raise ArtifactError(
                    make_artifact_error(
                        ArtifactErrorCode.ARTIFACT_NOT_FOUND,
                        f"Artifact '{artifact_id}' was not found in S3 store",
                        category=ErrorCategory.VALIDATION,
                        details={"artifact_id": artifact_id},
                    )
                )
            return StoredArtifactIndexEntry.model_validate(raw)

    def lookup_by_run_id(self, run_id: str) -> tuple[StoredArtifactIndexEntry, ...]:
        with self._lock:
            index = self._load_index()
            art_ids = index["by_run_id"].get(run_id, [])
            entries: list[StoredArtifactIndexEntry] = []
            for aid in art_ids:
                raw = index["by_artifact_id"].get(aid)
                if isinstance(raw, dict):
                    entries.append(StoredArtifactIndexEntry.model_validate(raw))
            return tuple(entries)

    def resolve_trusted_unit_paths(self, artifact_id: str) -> TrustedUnitPaths:
        """Resolve confined internal unit paths for S3 verification/load/export only."""
        entry = self.lookup_by_artifact_id(artifact_id)
        try:
            unit_dir = validate_managed_path(
                self._workspace,
                entry.unit_rel_dir,
                area=WorkspaceArea.ARTIFACTS,
                must_exist=False,
                allow_symlinks=False,
                reject_boundary_root=True,
            )
            pipeline_path = validate_managed_path(
                self._workspace,
                entry.pipeline_logical_locator,
                must_exist=False,
                allow_symlinks=False,
                reject_boundary_root=True,
            )
            manifest_path = validate_managed_path(
                self._workspace,
                entry.manifest_logical_locator,
                must_exist=False,
                allow_symlinks=False,
                reject_boundary_root=True,
            )
            requirements_path = validate_managed_path(
                self._workspace,
                entry.requirements_logical_locator,
                must_exist=False,
                allow_symlinks=False,
                reject_boundary_root=True,
            )
            verification_path = validate_managed_path(
                self._workspace,
                entry.verification_logical_locator,
                must_exist=False,
                allow_symlinks=False,
                reject_boundary_root=True,
            )
        except StorageError as exc:
            raise ArtifactError(
                make_artifact_error(
                    ArtifactErrorCode.PATH_UNSAFE,
                    "Artifact unit path failed workspace confinement validation",
                    category=ErrorCategory.VALIDATION,
                    cause=exc.error_info,
                )
            ) from exc

        return TrustedUnitPaths(
            entry=entry,
            unit_dir=unit_dir,
            pipeline_path=pipeline_path,
            manifest_path=manifest_path,
            requirements_path=requirements_path,
            verification_path=verification_path,
        )

    def read_manifest(self, artifact_id: str) -> ArtifactManifest:
        paths = self.resolve_trusted_unit_paths(artifact_id)
        if not paths.manifest_path.is_file():
            raise ArtifactError(
                make_artifact_error(
                    ArtifactErrorCode.ARTIFACT_UNAVAILABLE,
                    f"Manifest file missing for artifact '{artifact_id}'",
                    category=ErrorCategory.PERSISTENCE,
                )
            )
        try:
            return ArtifactManifest.model_validate_json(
                paths.manifest_path.read_text(encoding="utf-8")
            )
        except Exception as exc:
            raise ArtifactError(
                make_artifact_error(
                    ArtifactErrorCode.MANIFEST_INVALID,
                    f"Artifact manifest is invalid or corrupted: {type(exc).__name__}",
                    category=ErrorCategory.VALIDATION,
                )
            ) from exc

    def read_verification_report(self, artifact_id: str) -> ArtifactVerificationReport | None:
        paths = self.resolve_trusted_unit_paths(artifact_id)
        if not paths.verification_path.is_file():
            return None
        try:
            return ArtifactVerificationReport.model_validate_json(
                paths.verification_path.read_text(encoding="utf-8")
            )
        except Exception:
            return None

    def cleanup_incomplete_staging(self) -> tuple[str, ...]:
        """Remove any leftover .staging_* directories inside artifacts/runs/*/final_model."""
        artifacts_root = self._workspace.area_path(WorkspaceArea.ARTIFACTS)
        runs_dir = artifacts_root / "runs"
        if not runs_dir.is_dir():
            return ()
        removed: list[str] = []
        for run_dir in runs_dir.iterdir():
            if not run_dir.is_dir():
                continue
            final_dir = run_dir / "final_model"
            if not final_dir.is_dir():
                continue
            for child in final_dir.iterdir():
                if child.is_dir() and child.name.startswith(".staging_"):
                    rel = f"runs/{run_dir.name}/final_model/{child.name}"
                    out = safe_delete_directory(
                        self._workspace,
                        rel,
                        area=WorkspaceArea.ARTIFACTS,
                        missing_ok=True,
                    )
                    if out.ok:
                        removed.append(rel)
        return tuple(removed)

    def to_f3_artifact_reference(
        self,
        manifest: ArtifactManifest,
        entry: StoredArtifactIndexEntry,
    ) -> ArtifactReference:
        """Build an F3 ArtifactReference pointing to S3's single shared binary (zero copy)."""
        return ArtifactReference(
            artifact_id=manifest.artifact_id,
            kind=ArtifactKind.MODEL_PIPELINE,
            logical_name=f"{manifest.run_id}_{manifest.estimator_id}_v{manifest.artifact_version}",
            artifact_version=manifest.artifact_version,
            format_version=manifest.manifest_version,
            run_id=manifest.run_id,
            experiment_id=manifest.experiment_id,
            candidate_id=manifest.candidate_id,
            checksum=ChecksumInfo(digest=entry.checksum_sha256),
            logical_locator=entry.pipeline_logical_locator,
            extra_metadata={
                "model_family": manifest.model_family,
                "estimator_id": manifest.estimator_id,
                "task_type": manifest.task_type.value,
            },
        )
