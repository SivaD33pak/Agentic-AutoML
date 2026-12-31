"""S3.3 — Artifact integrity verification, trusted loading, and prediction smoke test."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from agentic_automl.artifacts.errors import (
    ArtifactError,
    ArtifactErrorCode,
    make_artifact_error,
)
from agentic_automl.artifacts.packager import _is_fitted_component
from agentic_automl.artifacts.schemas import (
    ArtifactLifecycleState,
    ArtifactManifest,
    ArtifactVerificationReport,
    InputFeatureSchema,
    VerificationCheckResult,
    VerificationCheckStatus,
    compute_manifest_provenance_signature,
)
from agentic_automl.artifacts.settings import ArtifactSettings
from agentic_automl.artifacts.store import SharedArtifactStore, TrustedUnitPaths
from agentic_automl.contracts import ErrorCategory, ErrorInfo
from agentic_automl.pipelines import PipelineTaskType
from agentic_automl.storage import verify_file_integrity


def reject_untrusted_artifact_path(path: Path | str) -> None:
    """Explicitly reject automatic loading of arbitrary external or user-uploaded files."""
    raise ArtifactError(
        make_artifact_error(
            ArtifactErrorCode.UNTRUSTED_ARTIFACT,
            "Automatic loading of untrusted or external serialized artifacts is forbidden; "
            "only S3-managed verified artifacts may be loaded",
            category=ErrorCategory.PRIVACY,
            details={"rejected_source": Path(str(path)).name},
        )
    )


def build_synthetic_smoke_input(schema: InputFeatureSchema, *, rows: int = 2) -> pd.DataFrame:
    """Build tiny non-sensitive schema-compatible input without touching real datasets."""
    data: dict[str, list[Any]] = {}
    for col in schema.columns:
        ltype = col.logical_type.lower()
        if col.role == "numerical" or ltype in {"integer", "float", "boolean"}:
            if ltype == "boolean":
                data[col.name] = [False if i % 2 == 0 else True for i in range(rows)]
            elif ltype == "integer":
                data[col.name] = [i + 1 for i in range(rows)]
            else:
                data[col.name] = [float(i) + 0.5 for i in range(rows)]
        else:
            data[col.name] = [f"synthetic_{i}" for i in range(rows)]
    return pd.DataFrame(data)


class ArtifactVerifier:
    """S3.3 multi-gate verifier promoting verified packages or failing safely."""

    def __init__(self, settings: ArtifactSettings | None = None) -> None:
        self._settings = settings if settings is not None else ArtifactSettings()

    def _fail_report(
        self,
        *,
        artifact_id: str,
        artifact_version: str,
        run_id: str,
        checks: list[VerificationCheckResult],
        error: ErrorInfo,
        smoke_rows: int = 0,
        smoke_shape: tuple[int, ...] = (),
        smoke_dur: float = 0.0,
    ) -> ArtifactVerificationReport:
        return ArtifactVerificationReport(
            artifact_id=artifact_id,
            artifact_version=artifact_version,
            run_id=run_id,
            lifecycle_state=ArtifactLifecycleState.VERIFICATION_FAILED,
            verified=False,
            checks=tuple(checks),
            smoke_test_rows=smoke_rows,
            smoke_test_output_shape=smoke_shape,
            smoke_test_duration_seconds=smoke_dur,
            error=error,
        )

    def _load_trusted_pipeline(self, paths: TrustedUnitPaths) -> Pipeline:
        """Load pipeline exclusively from an S3-verified managed workspace path."""
        obj = joblib.load(paths.pipeline_path)
        if not isinstance(obj, Pipeline) or not _is_fitted_component(obj):
            raise ArtifactError(
                make_artifact_error(
                    ArtifactErrorCode.UNFITTED_PIPELINE,
                    "Loaded artifact object is not a fitted sklearn Pipeline",
                    category=ErrorCategory.VALIDATION,
                )
            )
        return obj

    def check_live_integrity(
        self,
        store: SharedArtifactStore,
        artifact_id: str,
    ) -> tuple[bool, ArtifactManifest | None, ErrorInfo | None]:
        """Fast completeness, manifest-signature, and SHA-256 check (no model load)."""
        try:
            paths = store.resolve_trusted_unit_paths(artifact_id)
        except ArtifactError as exc:
            return False, None, exc.error_info

        if not (
            paths.pipeline_path.is_file()
            and paths.manifest_path.is_file()
            and paths.requirements_path.is_file()
        ):
            return (
                False,
                None,
                make_artifact_error(
                    ArtifactErrorCode.ARTIFACT_UNAVAILABLE,
                    "One or more required artifact files are missing from S3 store",
                    category=ErrorCategory.PERSISTENCE,
                ),
            )

        try:
            manifest = store.read_manifest(artifact_id)
        except ArtifactError as exc:
            return False, None, exc.error_info

        entry = paths.entry
        expected_sig = compute_manifest_provenance_signature(
            artifact_id=manifest.artifact_id,
            artifact_version=manifest.artifact_version,
            run_id=manifest.run_id,
            experiment_id=manifest.experiment_id,
            candidate_id=manifest.candidate_id,
            selection_record_id=manifest.selection_record_id,
            pipeline_config_hash=manifest.pipeline_config_hash,
            pipeline_checksum_sha256=manifest.pipeline_checksum.digest,
            pipeline_size_bytes=manifest.pipeline_size_bytes,
            trusted_producer=manifest.trusted_producer,
        )
        if (
            manifest.artifact_id != entry.artifact_id
            or manifest.artifact_version != entry.artifact_version
            or manifest.run_id != entry.run_id
            or manifest.trusted_producer != "agentic_automl.s3"
            or manifest.provenance_signature_sha256 != expected_sig
            or manifest.pipeline_checksum.digest != entry.checksum_sha256
        ):
            return (
                False,
                manifest,
                make_artifact_error(
                    ArtifactErrorCode.MANIFEST_INVALID,
                    "Artifact manifest identity or provenance signature consistency check failed",
                    category=ErrorCategory.VALIDATION,
                ),
            )

        chk = verify_file_integrity(
            store.workspace,
            entry.pipeline_logical_locator,
            manifest.pipeline_checksum,
            expected_size_bytes=manifest.pipeline_size_bytes,
        )
        if not chk.ok:
            return (
                False,
                manifest,
                make_artifact_error(
                    ArtifactErrorCode.CHECKSUM_MISMATCH,
                    "Artifact SHA-256 checksum or size verification failed against stored bytes",
                    category=ErrorCategory.PERSISTENCE,
                    cause=chk.error,
                ),
            )
        return True, manifest, None

    def verify_stored_artifact(
        self,
        store: SharedArtifactStore,
        artifact_id: str,
        *,
        persist_result: bool = True,
    ) -> ArtifactVerificationReport:
        """Execute all S3.3 verification gates before allowing retrieval/export."""
        entry = store.lookup_by_artifact_id(artifact_id)
        checks: list[VerificationCheckResult] = []
        paths = store.resolve_trusted_unit_paths(artifact_id)

        # 1. Completeness
        missing_files = [
            name
            for name, p in (
                (Path(entry.pipeline_logical_locator).name, paths.pipeline_path),
                ("manifest.json", paths.manifest_path),
                (Path(entry.requirements_logical_locator).name, paths.requirements_path),
            )
            if not p.is_file()
        ]
        if missing_files:
            err = make_artifact_error(
                ArtifactErrorCode.ARTIFACT_UNAVAILABLE,
                f"Required artifact files missing: {', '.join(missing_files)}",
                category=ErrorCategory.PERSISTENCE,
            )
            checks.append(
                VerificationCheckResult(
                    name="completeness",
                    status=VerificationCheckStatus.FAILED,
                    detail=err.message,
                )
            )
            rep = self._fail_report(
                artifact_id=entry.artifact_id,
                artifact_version=entry.artifact_version,
                run_id=entry.run_id,
                checks=checks,
                error=err,
            )
            if persist_result:
                store.update_verification_state(artifact_id, report=rep)
            return rep

        checks.append(
            VerificationCheckResult(
                name="completeness",
                status=VerificationCheckStatus.PASSED,
                detail="All required package files present inside managed S3 store",
            )
        )

        # 2 & 3. Manifest consistency + SHA-256 checksum
        ok_int, manifest, int_err = self.check_live_integrity(store, artifact_id)
        if not ok_int or manifest is None:
            err = int_err or make_artifact_error(
                ArtifactErrorCode.VERIFICATION_FAILED,
                "Manifest or checksum verification failed",
                category=ErrorCategory.VALIDATION,
            )
            failed_name = (
                "checksum_integrity"
                if err.code == ArtifactErrorCode.CHECKSUM_MISMATCH.value
                else "manifest_consistency"
            )
            checks.append(
                VerificationCheckResult(
                    name=failed_name,
                    status=VerificationCheckStatus.FAILED,
                    detail=err.message,
                )
            )
            rep = self._fail_report(
                artifact_id=entry.artifact_id,
                artifact_version=entry.artifact_version,
                run_id=entry.run_id,
                checks=checks,
                error=err,
            )
            if persist_result:
                store.update_verification_state(artifact_id, report=rep)
            return rep

        checks.append(
            VerificationCheckResult(
                name="manifest_consistency",
                status=VerificationCheckStatus.PASSED,
                detail="Manifest identity, schema, and provenance signature match S3 index",
            )
        )
        checks.append(
            VerificationCheckResult(
                name="checksum_integrity",
                status=VerificationCheckStatus.PASSED,
                detail="SHA-256 digest and byte size match serialized pipeline file",
            )
        )

        # 4. Trusted load check
        try:
            pipeline = self._load_trusted_pipeline(paths)
        except ArtifactError as exc:
            checks.append(
                VerificationCheckResult(
                    name="trusted_load",
                    status=VerificationCheckStatus.FAILED,
                    detail=exc.error_info.message,
                )
            )
            rep = self._fail_report(
                artifact_id=entry.artifact_id,
                artifact_version=entry.artifact_version,
                run_id=entry.run_id,
                checks=checks,
                error=exc.error_info,
            )
            if persist_result:
                store.update_verification_state(artifact_id, report=rep)
            return rep
        except Exception as exc:
            err = make_artifact_error(
                ArtifactErrorCode.VERIFICATION_FAILED,
                f"Trusted pipeline deserialization failed: {type(exc).__name__}",
                category=ErrorCategory.EXECUTION,
            )
            checks.append(
                VerificationCheckResult(
                    name="trusted_load",
                    status=VerificationCheckStatus.FAILED,
                    detail=err.message,
                )
            )
            rep = self._fail_report(
                artifact_id=entry.artifact_id,
                artifact_version=entry.artifact_version,
                run_id=entry.run_id,
                checks=checks,
                error=err,
            )
            if persist_result:
                store.update_verification_state(artifact_id, report=rep)
            return rep

        checks.append(
            VerificationCheckResult(
                name="trusted_load",
                status=VerificationCheckStatus.PASSED,
                detail="Pipeline loaded via trusted S3 store boundary and confirmed fitted",
            )
        )

        # 5. Bounded prediction smoke test (non-sensitive synthetic schema input only)
        smoke_rows = self._settings.smoke_test_rows
        smoke_df = build_synthetic_smoke_input(manifest.input_feature_schema, rows=smoke_rows)
        t0 = time.monotonic()
        try:
            preds = pipeline.predict(smoke_df)
            elapsed = max(0.0, time.monotonic() - t0)
            if elapsed > self._settings.smoke_test_timeout_seconds:
                raise TimeoutError("Smoke test prediction exceeded configured timeout")
            pred_arr = np.asarray(preds)
            if pred_arr.shape[0] != smoke_rows:
                raise ValueError(
                    f"Expected {smoke_rows} predictions, got shape {pred_arr.shape}"
                )
            if manifest.task_type == PipelineTaskType.REGRESSION:
                for val in pred_arr.ravel():
                    if not math.isfinite(float(val)):
                        raise ValueError("Regression smoke test produced non-finite prediction")
            else:
                for val in pred_arr.ravel():
                    if pd.isna(val):
                        raise ValueError("Classification smoke test produced missing prediction")
        except Exception as exc:
            elapsed = max(0.0, time.monotonic() - t0)
            err = make_artifact_error(
                ArtifactErrorCode.SMOKE_TEST_FAILED,
                f"Prediction smoke test failed: {type(exc).__name__}: {exc}",
                category=ErrorCategory.EXECUTION,
            )
            checks.append(
                VerificationCheckResult(
                    name="prediction_smoke_test",
                    status=VerificationCheckStatus.FAILED,
                    detail=err.message,
                )
            )
            rep = self._fail_report(
                artifact_id=entry.artifact_id,
                artifact_version=entry.artifact_version,
                run_id=entry.run_id,
                checks=checks,
                error=err,
                smoke_rows=smoke_rows,
                smoke_dur=elapsed,
            )
            if persist_result:
                store.update_verification_state(artifact_id, report=rep)
            return rep

        checks.append(
            VerificationCheckResult(
                name="prediction_smoke_test",
                status=VerificationCheckStatus.PASSED,
                detail=(
                    f"Synthetic {smoke_rows}-row prediction smoke test passed without "
                    "metric evaluation or final-test access"
                ),
            )
        )
        rep = ArtifactVerificationReport(
            artifact_id=entry.artifact_id,
            artifact_version=entry.artifact_version,
            run_id=entry.run_id,
            lifecycle_state=ArtifactLifecycleState.VERIFIED_AVAILABLE,
            verified=True,
            checks=tuple(checks),
            smoke_test_rows=smoke_rows,
            smoke_test_output_shape=tuple(int(d) for d in pred_arr.shape),
            smoke_test_duration_seconds=elapsed,
            error=None,
        )
        if persist_result:
            store.update_verification_state(artifact_id, report=rep)
        return rep
