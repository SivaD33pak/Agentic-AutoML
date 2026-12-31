"""S3.4 — Authoritative ArtifactManager coordinating package, verify, E1 ref, and export."""

from __future__ import annotations

import io
import zipfile
from typing import Any

from sklearn.pipeline import Pipeline

from agentic_automl.artifacts.errors import (
    ArtifactError,
    ArtifactErrorCode,
    make_artifact_error,
)
from agentic_automl.artifacts.packager import PipelinePackager
from agentic_automl.artifacts.schemas import (
    ArtifactLifecycleState,
    ArtifactManifest,
    ArtifactSummary,
    ArtifactVerificationReport,
    ExportedPackageBundle,
    PackagingAuthorization,
)
from agentic_automl.artifacts.settings import ArtifactSettings
from agentic_automl.artifacts.store import SharedArtifactStore, StoredArtifactIndexEntry
from agentic_automl.artifacts.verifier import ArtifactVerifier
from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import (
    ArtifactReference,
    ConfigReference,
    CorrelationId,
    ErrorCategory,
    ErrorInfo,
    ExperimentId,
    RunId,
)
from agentic_automl.data import DatasetProfile
from agentic_automl.evaluation import SelectionRecord
from agentic_automl.pipelines import PipelineSpecification
from agentic_automl.storage import sha256_bytes


class ArtifactManager:
    """Authoritative S3 lifecycle manager for final fitted model/pipeline artifacts."""

    def __init__(
        self,
        workspace: ManagedWorkspace,
        settings: ArtifactSettings | None = None,
    ) -> None:
        self._workspace = workspace
        self._settings = settings if settings is not None else ArtifactSettings()
        self._packager = PipelinePackager(self._settings)
        self._store = SharedArtifactStore(workspace)
        self._verifier = ArtifactVerifier(self._settings)

    @property
    def store(self) -> SharedArtifactStore:
        return self._store

    @property
    def verifier(self) -> ArtifactVerifier:
        return self._verifier

    def _entry_to_summary(
        self,
        entry: StoredArtifactIndexEntry,
        *,
        manifest: ArtifactManifest | None,
        verification: ArtifactVerificationReport | None,
        live_state: ArtifactLifecycleState,
        live_error: ErrorInfo | None = None,
    ) -> ArtifactSummary:
        task_type = (
            manifest.task_type
            if manifest is not None
            else (verification.run_id and None)  # type: ignore[truthy-bool]
        )
        # Fallback task_type only if manifest missing/corrupt; re-read from manifest when valid.
        from agentic_automl.pipelines import PipelineTaskType

        eff_task = task_type if isinstance(task_type, PipelineTaskType) else (
            PipelineTaskType.REGRESSION
        )
        return ArtifactSummary(
            artifact_id=entry.artifact_id,
            artifact_version=entry.artifact_version,
            run_id=entry.run_id,
            experiment_id=entry.experiment_id,
            candidate_id=entry.candidate_id,
            model_family=entry.model_family,
            estimator_id=entry.estimator_id,
            task_type=eff_task,
            lifecycle_state=live_state,
            verified=(live_state == ArtifactLifecycleState.VERIFIED_AVAILABLE),
            checksum_sha256=entry.checksum_sha256,
            pipeline_size_bytes=entry.pipeline_size_bytes,
            logical_locator=entry.pipeline_logical_locator,
            created_at=entry.created_at,
            report_reference=manifest.report_reference if manifest is not None else None,
            verification_error=(
                live_error
                if live_error is not None
                else (verification.error if verification is not None else None)
            ),
            unavailable_provenance_fields=(
                manifest.unavailable_provenance_fields if manifest is not None else ()
            ),
        )

    def package_and_verify(
        self,
        *,
        pipeline: Any,
        spec: PipelineSpecification,
        selection_record: SelectionRecord,
        authorization: PackagingAuthorization | None,
        run_id: RunId,
        experiment_id: ExperimentId,
        correlation_id: CorrelationId,
        pipeline_config_hash: str,
        artifact_version: str | None = None,
        artifact_id: str | None = None,
        model_family: str | None = None,
        dataset_profile: DatasetProfile | None = None,
        report_reference: ArtifactReference | None = None,
        random_seed: int | None = None,
        config_reference: ConfigReference | None = None,
        validation_score: float | None = None,
        validation_protocol: str | None = None,
        split_id: str | None = None,
        experiment_repository: Any | None = None,
    ) -> tuple[
        ArtifactSummary,
        ArtifactManifest,
        ArtifactVerificationReport,
        ArtifactReference | None,
    ]:
        """Package finalized pipeline, write atomically, verify gates, and register E1 ref."""
        eff_version = (
            artifact_version
            if artifact_version is not None
            else self._store.next_version_for_run(run_id)
        )
        prepared = self._packager.prepare_package(
            pipeline=pipeline,
            spec=spec,
            selection_record=selection_record,
            authorization=authorization,
            run_id=run_id,
            experiment_id=experiment_id,
            correlation_id=correlation_id,
            pipeline_config_hash=pipeline_config_hash,
            artifact_version=eff_version,
            artifact_id=artifact_id,
            model_family=model_family,
            dataset_profile=dataset_profile,
            report_reference=report_reference,
            random_seed=random_seed,
            config_reference=config_reference,
            validation_score=validation_score,
            validation_protocol=validation_protocol,
            split_id=split_id,
        )
        entry = self._store.write_package(prepared)
        verification = self._verifier.verify_stored_artifact(self._store, entry.artifact_id)
        updated_entry = self._store.lookup_by_artifact_id(entry.artifact_id)

        f3_ref: ArtifactReference | None = None
        if verification.verified:
            f3_ref = self._store.to_f3_artifact_reference(prepared.manifest, updated_entry)
            if experiment_repository is not None:
                from agentic_automl.memory.schemas import (
                    ArtifactAvailabilityState,
                    ExperimentArtifactRecord,
                )

                experiment_repository.record_artifact_reference(
                    ExperimentArtifactRecord.from_f3_reference(
                        f3_ref,
                        run_id=run_id,
                        availability_state=ArtifactAvailabilityState.AVAILABLE,
                    )
                )

        summary = self._entry_to_summary(
            updated_entry,
            manifest=prepared.manifest,
            verification=verification,
            live_state=verification.lifecycle_state,
            live_error=verification.error,
        )
        return summary, prepared.manifest, verification, f3_ref

    def get_artifact_summary(
        self,
        artifact_id: str,
        *,
        reverify_integrity: bool = True,
    ) -> ArtifactSummary:
        """Return S3's authoritative summary, detecting any post-write corruption/removal."""
        entry = self._store.lookup_by_artifact_id(artifact_id)
        verification = self._store.read_verification_report(artifact_id)
        manifest: ArtifactManifest | None = None
        live_state = entry.lifecycle_state
        live_error: ErrorInfo | None = verification.error if verification else None

        if reverify_integrity:
            ok, manifest, err = self._verifier.check_live_integrity(self._store, artifact_id)
            if not ok:
                live_state = (
                    ArtifactLifecycleState.UNAVAILABLE
                    if err and err.code == ArtifactErrorCode.ARTIFACT_UNAVAILABLE.value
                    else ArtifactLifecycleState.VERIFICATION_FAILED
                )
                live_error = err
        else:
            try:
                manifest = self._store.read_manifest(artifact_id)
            except ArtifactError as exc:
                live_state = ArtifactLifecycleState.VERIFICATION_FAILED
                live_error = exc.error_info

        return self._entry_to_summary(
            entry,
            manifest=manifest,
            verification=verification,
            live_state=live_state,
            live_error=live_error,
        )

    def list_run_artifacts(
        self,
        run_id: str,
        *,
        experiment_repository: Any | None = None,
        reverify_integrity: bool = True,
    ) -> tuple[ArtifactSummary, ...]:
        """List authoritative S3 artifact summaries for a run (stale E1 cannot override)."""
        entries = self._store.lookup_by_run_id(run_id)
        summaries: list[ArtifactSummary] = []
        for entry in entries:
            summary = self.get_artifact_summary(
                entry.artifact_id,
                reverify_integrity=reverify_integrity,
            )
            summaries.append(summary)
            if experiment_repository is not None and not summary.verified:
                try:
                    from agentic_automl.memory.schemas import ArtifactAvailabilityState

                    state = (
                        ArtifactAvailabilityState.UNAVAILABLE
                        if summary.lifecycle_state == ArtifactLifecycleState.UNAVAILABLE
                        else ArtifactAvailabilityState.VERIFICATION_FAILED
                    )
                    experiment_repository.update_artifact_availability(entry.artifact_id, state)
                except Exception:  # noqa: BLE001
                    pass
        return tuple(summaries)

    def load_verified_pipeline(self, artifact_id: str) -> Pipeline:
        """Load a fitted pipeline only if S3 verification and live integrity checks pass."""
        summary = self.get_artifact_summary(artifact_id, reverify_integrity=True)
        if not summary.verified:
            raise ArtifactError(
                make_artifact_error(
                    ArtifactErrorCode.ARTIFACT_UNAVAILABLE,
                    f"Artifact '{artifact_id}' is not verified/available for loading",
                    category=ErrorCategory.VALIDATION,
                    cause=summary.verification_error,
                )
            )
        report = self._verifier.verify_stored_artifact(
            self._store,
            artifact_id,
            persist_result=False,
        )
        if not report.verified:
            raise ArtifactError(
                report.error
                or make_artifact_error(
                    ArtifactErrorCode.VERIFICATION_FAILED,
                    f"Artifact '{artifact_id}' failed verification checks",
                    category=ErrorCategory.VALIDATION,
                )
            )
        paths = self._store.resolve_trusted_unit_paths(artifact_id)
        return self._verifier._load_trusted_pipeline(paths)

    def export_verified_package(self, artifact_id: str) -> ExportedPackageBundle:
        """Export complete verified package + manifest as an in-memory .zip bundle."""
        summary = self.get_artifact_summary(artifact_id, reverify_integrity=True)
        if not summary.verified:
            raise ArtifactError(
                make_artifact_error(
                    ArtifactErrorCode.EXPORT_FORBIDDEN,
                    f"Unverified or corrupted artifact '{artifact_id}' cannot be exported",
                    category=ErrorCategory.VALIDATION,
                    cause=summary.verification_error,
                )
            )

        manifest = self._store.read_manifest(artifact_id)
        verification = self._store.read_verification_report(artifact_id)
        if verification is None or not verification.verified:
            raise ArtifactError(
                make_artifact_error(
                    ArtifactErrorCode.EXPORT_FORBIDDEN,
                    f"Verification record missing or failed for artifact '{artifact_id}'",
                    category=ErrorCategory.VALIDATION,
                )
            )

        paths = self._store.resolve_trusted_unit_paths(artifact_id)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(paths.pipeline_path, arcname=manifest.pipeline_filename)
            zf.write(paths.manifest_path, arcname="manifest.json")
            zf.write(paths.requirements_path, arcname=manifest.requirements_filename)
            if paths.verification_path.is_file():
                zf.write(paths.verification_path, arcname="verification.json")

        zip_bytes = buf.getvalue()
        if len(zip_bytes) > self._settings.max_export_zip_bytes:
            raise ArtifactError(
                make_artifact_error(
                    ArtifactErrorCode.STORAGE_FAILED,
                    "Exported artifact archive exceeds configured max_export_zip_bytes",
                    category=ErrorCategory.RESOURCE,
                )
            )
        zip_chk = sha256_bytes(zip_bytes)
        filename = f"{manifest.run_id}_{manifest.artifact_id}_v{manifest.artifact_version}.zip"
        return ExportedPackageBundle(
            artifact_id=manifest.artifact_id,
            artifact_version=manifest.artifact_version,
            filename=filename,
            zip_bytes=zip_bytes,
            zip_sha256=zip_chk.digest,
            manifest=manifest,
            verification=verification,
        )
