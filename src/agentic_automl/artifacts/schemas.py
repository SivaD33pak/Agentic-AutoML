"""S3 Typed contracts for artifact authorization, manifest, verification, and export."""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agentic_automl.contracts import (
    ArtifactId,
    ArtifactReference,
    CandidateId,
    ChecksumInfo,
    ConfigReference,
    ContractMetadata,
    CorrelationId,
    DatasetReference,
    ErrorInfo,
    ExperimentId,
    RunId,
    UtcDatetime,
    utc_now,
)
from agentic_automl.contracts.metadata import (
    contains_secret_or_unsafe_text,
    is_sensitive_key,
    is_unrestricted_filesystem_path,
)
from agentic_automl.pipelines import PipelineTaskType

_FORBIDDEN_ARTIFACT_MARKERS = (
    "alias_to_original",
    "original_to_alias",
    "raw_rows",
    "raw_records",
    "dataset_rows",
    "protected_mapping",
)
_PII_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PII_SSN_RE = re.compile(r"(?<![.\d-])\d{3}-\d{2}-\d{4}(?![.\d-])")
_PII_CARD_RE = re.compile(r"(?<![.\d])(?:\d{4}[-\s]?){3}\d{4}(?![.\d])")


def assert_artifact_safe_text(value: str, *, field_name: str, reject_paths: bool = True) -> str:
    """Reject secrets, tracebacks, raw PII, protected markers, and unrestricted host paths."""
    reason = contains_secret_or_unsafe_text(value)
    if reason is not None:
        raise ValueError(f"{field_name} contains unsafe text ({reason})")
    if reject_paths and is_unrestricted_filesystem_path(value):
        raise ValueError(f"{field_name} must not expose host filesystem paths")
    lowered = value.lower()
    for marker in _FORBIDDEN_ARTIFACT_MARKERS:
        if marker in lowered:
            raise ValueError(f"{field_name} must not contain raw dataset or protected mapping data")
    if _PII_EMAIL_RE.search(value) or _PII_SSN_RE.search(value) or _PII_CARD_RE.search(value):
        raise ValueError(f"{field_name} must not contain raw PII values")
    return value


def assert_artifact_safe_mapping(
    mapping: Mapping[str, Any], *, field_name: str
) -> dict[str, Any]:
    """Recursively verify artifact metadata contains no secrets, raw rows, or host paths."""
    cleaned: dict[str, Any] = {}
    for raw_k, raw_v in mapping.items():
        key = str(raw_k)
        key_lower = key.strip().lower()
        if is_sensitive_key(key) or any(m in key_lower for m in _FORBIDDEN_ARTIFACT_MARKERS):
            raise ValueError(f"{field_name} contains forbidden sensitive key '{key}'")
        if isinstance(raw_v, str):
            assert_artifact_safe_text(raw_v, field_name=f"{field_name}.{key}")
            cleaned[key] = raw_v
        elif isinstance(raw_v, Mapping):
            cleaned[key] = assert_artifact_safe_mapping(raw_v, field_name=f"{field_name}.{key}")
        elif isinstance(raw_v, (list, tuple)):
            items: list[Any] = []
            for idx, item in enumerate(raw_v):
                if isinstance(item, str):
                    assert_artifact_safe_text(item, field_name=f"{field_name}.{key}[{idx}]")
                    items.append(item)
                elif isinstance(item, Mapping):
                    items.append(
                        assert_artifact_safe_mapping(item, field_name=f"{field_name}.{key}[{idx}]")
                    )
                else:
                    items.append(item)
            cleaned[key] = items
        else:
            cleaned[key] = raw_v
    return cleaned


class ArtifactLifecycleState(StrEnum):
    """Authoritative S3 lifecycle & availability states."""

    PACKAGING = "packaging"
    UNVERIFIED = "unverified"
    VERIFIED_AVAILABLE = "verified_available"
    VERIFICATION_FAILED = "verification_failed"
    UNAVAILABLE = "unavailable"


class VerificationCheckStatus(StrEnum):
    """Outcome of one individual S3.3 verification gate."""

    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


class VerificationCheckResult(BaseModel):
    """Single S3.3 verification gate check result."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=2, max_length=64)
    status: VerificationCheckStatus
    detail: str = Field(min_length=1, max_length=512)


def compute_packaging_auth_signature(
    *,
    authorization_id: str,
    run_id: str,
    selection_record_id: str,
    candidate_id: str,
    experiment_id: str,
    dataset_id: str,
    dataset_version: str,
    dataset_fingerprint_sha256: str,
    pipeline_config_hash: str,
    authorized_by: str,
) -> str:
    """Compute canonical SHA-256 signature binding an A1 PackagingAuthorization."""
    payload = {
        "authorization_id": authorization_id,
        "run_id": run_id,
        "selection_record_id": selection_record_id,
        "candidate_id": candidate_id,
        "experiment_id": experiment_id,
        "dataset_id": dataset_id,
        "dataset_version": dataset_version,
        "dataset_fingerprint_sha256": dataset_fingerprint_sha256,
        "pipeline_config_hash": pipeline_config_hash,
        "authorized_by": authorized_by,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


class PackagingAuthorization(BaseModel):
    """A1-issued authorization allowing S3 to package the M3-selected finalized pipeline."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    authorization_id: str = Field(min_length=3, max_length=128)
    run_id: RunId
    selection_record_id: str = Field(min_length=3, max_length=128)
    candidate_id: CandidateId
    experiment_id: ExperimentId
    dataset_id: str = Field(min_length=1, max_length=128)
    dataset_version: str = Field(min_length=1, max_length=64)
    dataset_fingerprint_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    pipeline_config_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    authorized_by: str = Field(default="A1", pattern=r"^A1$")
    issued_at: UtcDatetime = Field(default_factory=utc_now)
    signature_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


def issue_packaging_authorization(
    *,
    run_id: RunId,
    selection_record_id: str,
    candidate_id: CandidateId,
    experiment_id: ExperimentId,
    dataset_reference: DatasetReference,
    pipeline_config_hash: str,
    authorization_id: str | None = None,
) -> PackagingAuthorization:
    """Issue a signed A1 PackagingAuthorization bound to exact run/selection/pipeline targets."""
    auth_id = authorization_id or f"pkgauth_{uuid.uuid4().hex[:12]}"
    sig = compute_packaging_auth_signature(
        authorization_id=auth_id,
        run_id=run_id,
        selection_record_id=selection_record_id,
        candidate_id=candidate_id,
        experiment_id=experiment_id,
        dataset_id=dataset_reference.dataset_id,
        dataset_version=dataset_reference.dataset_version,
        dataset_fingerprint_sha256=dataset_reference.fingerprint_sha256,
        pipeline_config_hash=pipeline_config_hash,
        authorized_by="A1",
    )
    return PackagingAuthorization(
        authorization_id=auth_id,
        run_id=run_id,
        selection_record_id=selection_record_id,
        candidate_id=candidate_id,
        experiment_id=experiment_id,
        dataset_id=dataset_reference.dataset_id,
        dataset_version=dataset_reference.dataset_version,
        dataset_fingerprint_sha256=dataset_reference.fingerprint_sha256,
        pipeline_config_hash=pipeline_config_hash,
        authorized_by="A1",
        signature_sha256=sig,
    )


def verify_packaging_authorization(
    auth: PackagingAuthorization | None,
    *,
    run_id: str,
    selection_record_id: str,
    candidate_id: str,
    experiment_id: str,
    dataset_reference: DatasetReference,
    pipeline_config_hash: str,
) -> tuple[bool, str | None]:
    """Deterministically verify an A1 PackagingAuthorization matches the exact target."""
    if auth is None:
        return False, "Packaging requires an explicit A1 PackagingAuthorization"
    if auth.authorized_by != "A1":
        return False, f"Packaging must be authorized by A1, got '{auth.authorized_by}'"
    if auth.run_id != run_id:
        return False, "Packaging authorization run_id mismatch"
    if auth.selection_record_id != selection_record_id:
        return False, "Packaging authorization selection_record_id mismatch"
    if auth.candidate_id != candidate_id:
        return False, "Packaging authorization candidate_id mismatch"
    if auth.experiment_id != experiment_id:
        return False, "Packaging authorization experiment_id mismatch"
    if (
        auth.dataset_id != dataset_reference.dataset_id
        or auth.dataset_version != dataset_reference.dataset_version
        or auth.dataset_fingerprint_sha256 != dataset_reference.fingerprint_sha256
    ):
        return False, "Packaging authorization dataset identity/version/fingerprint mismatch"
    if auth.pipeline_config_hash != pipeline_config_hash:
        return False, "Packaging authorization pipeline_config_hash mismatch"
    expected_sig = compute_packaging_auth_signature(
        authorization_id=auth.authorization_id,
        run_id=auth.run_id,
        selection_record_id=auth.selection_record_id,
        candidate_id=auth.candidate_id,
        experiment_id=auth.experiment_id,
        dataset_id=auth.dataset_id,
        dataset_version=auth.dataset_version,
        dataset_fingerprint_sha256=auth.dataset_fingerprint_sha256,
        pipeline_config_hash=auth.pipeline_config_hash,
        authorized_by=auth.authorized_by,
    )
    if auth.signature_sha256 != expected_sig:
        return False, "Packaging authorization signature verification failed"
    return True, None


class FeatureColumnSpec(BaseModel):
    """Expected inference input feature schema entry (no raw values)."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=256)
    logical_type: str = Field(min_length=1, max_length=64)
    nullable: bool = True
    role: str = Field(pattern=r"^(numerical|categorical)$")

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        return assert_artifact_safe_text(value, field_name="feature.name")


class InputFeatureSchema(BaseModel):
    """Complete expected input schema preserved in ArtifactManifest."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    columns: tuple[FeatureColumnSpec, ...] = Field(min_length=1)
    target_column: str = Field(min_length=1, max_length=256)
    task_type: PipelineTaskType

    @field_validator("target_column")
    @classmethod
    def _validate_target(cls, value: str) -> str:
        return assert_artifact_safe_text(value, field_name="input_feature_schema.target_column")


class EvaluationProvenanceRef(BaseModel):
    """Provenance summary linking an artifact back to M3/M1 evaluation records."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    selection_record_id: str = Field(min_length=3, max_length=128)
    primary_metric: str = Field(min_length=1, max_length=64)
    direction: str = Field(pattern=r"^(maximize|minimize)$")
    validation_protocol: str | None = Field(default=None, max_length=64)
    split_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    validation_score: float | None = None
    final_test_evaluated: bool = False
    final_test_authorization_id: str | None = Field(default=None, max_length=128)
    final_test_score: float | None = None
    unavailable_fields: tuple[str, ...] = ()


def compute_manifest_provenance_signature(
    *,
    artifact_id: str,
    artifact_version: str,
    run_id: str,
    experiment_id: str,
    candidate_id: str,
    selection_record_id: str,
    pipeline_config_hash: str,
    pipeline_checksum_sha256: str,
    pipeline_size_bytes: int,
    trusted_producer: str,
) -> str:
    """Compute canonical SHA-256 provenance signature over core manifest identity fields."""
    payload = {
        "artifact_id": artifact_id,
        "artifact_version": artifact_version,
        "run_id": run_id,
        "experiment_id": experiment_id,
        "candidate_id": candidate_id,
        "selection_record_id": selection_record_id,
        "pipeline_config_hash": pipeline_config_hash,
        "pipeline_checksum_sha256": pipeline_checksum_sha256,
        "pipeline_size_bytes": pipeline_size_bytes,
        "trusted_producer": trusted_producer,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


class ArtifactManifest(BaseModel):
    """F3-composed S3 artifact manifest preserving provenance without raw data or host paths."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="s3.artifact_manifest", producer="S3")
    )
    artifact_id: ArtifactId
    artifact_version: str = Field(min_length=1, max_length=32)
    manifest_version: str = Field(default="s3-1.0", min_length=1, max_length=32)
    run_id: RunId
    experiment_id: ExperimentId
    candidate_id: CandidateId
    selection_record_id: str = Field(min_length=3, max_length=128)
    correlation_id: CorrelationId
    dataset_reference: DatasetReference
    task_type: PipelineTaskType
    target_column: str = Field(min_length=1, max_length=256)
    model_family: str = Field(min_length=2, max_length=64)
    estimator_id: str = Field(min_length=2, max_length=64)
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    preprocessing_steps: tuple[str, ...] = ()
    preprocessing_config: dict[str, Any] = Field(default_factory=dict)
    pipeline_spec_version: str = Field(min_length=1, max_length=32)
    registry_version: str = Field(min_length=1, max_length=32)
    pipeline_config_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    input_feature_schema: InputFeatureSchema
    evaluation_reference: EvaluationProvenanceRef
    report_reference: ArtifactReference | None = None
    runtime_versions: dict[str, str] = Field(default_factory=dict)
    random_seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    config_reference: ConfigReference | None = None
    serialization_format: str = Field(default="joblib", pattern=r"^joblib$")
    pipeline_filename: str = Field(default="model_pipeline.joblib", min_length=1, max_length=128)
    requirements_filename: str = Field(default="requirements.txt", min_length=1, max_length=128)
    pipeline_checksum: ChecksumInfo
    pipeline_size_bytes: int = Field(ge=1)
    trusted_producer: str = Field(default="agentic_automl.s3", min_length=3, max_length=64)
    provenance_signature_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    unavailable_provenance_fields: tuple[str, ...] = ()
    created_at: UtcDatetime = Field(default_factory=utc_now)

    @field_validator("target_column", "model_family", "estimator_id")
    @classmethod
    def _validate_safe_strings(cls, value: str) -> str:
        return assert_artifact_safe_text(value, field_name="manifest.field")

    @field_validator("hyperparameters", "preprocessing_config", "runtime_versions")
    @classmethod
    def _validate_safe_mappings(cls, value: dict[str, Any]) -> dict[str, Any]:
        return assert_artifact_safe_mapping(value, field_name="manifest.mapping")

    @model_validator(mode="after")
    def _validate_manifest_invariants(self) -> ArtifactManifest:
        if self.metadata.schema_name != "s3.artifact_manifest":
            raise ValueError("ArtifactManifest metadata.schema_name must be 's3.artifact_manifest'")
        if "/" in self.pipeline_filename or "\\" in self.pipeline_filename:
            raise ValueError("pipeline_filename must be a single filename")
        if "/" in self.requirements_filename or "\\" in self.requirements_filename:
            raise ValueError("requirements_filename must be a single filename")
        return self


class ArtifactVerificationReport(BaseModel):
    """Structured S3.3 verification outcome separate from experiment/evaluation outcomes."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    artifact_id: ArtifactId
    artifact_version: str = Field(min_length=1, max_length=32)
    run_id: RunId
    lifecycle_state: ArtifactLifecycleState
    verified: bool
    checks: tuple[VerificationCheckResult, ...] = ()
    smoke_test_rows: int = Field(default=0, ge=0)
    smoke_test_output_shape: tuple[int, ...] = ()
    smoke_test_duration_seconds: float = Field(default=0.0, ge=0.0)
    distinguished_from_experiment_outcome: bool = True
    security_note: str = Field(
        default=(
            "SHA-256 verification detects byte-level corruption/tampering only; it does not "
            "prove arbitrary serialized code is safe. Auto-load is restricted to trusted "
            "application-generated S3 artifacts."
        ),
        min_length=10,
        max_length=512,
    )
    error: ErrorInfo | None = None
    verified_at: UtcDatetime = Field(default_factory=utc_now)


class ArtifactSummary(BaseModel):
    """Safe UI/API DTO representing S3's authoritative artifact state without host paths."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    artifact_id: ArtifactId
    artifact_version: str = Field(min_length=1, max_length=32)
    run_id: RunId
    experiment_id: ExperimentId
    candidate_id: CandidateId
    model_family: str = Field(min_length=2, max_length=64)
    estimator_id: str = Field(min_length=2, max_length=64)
    task_type: PipelineTaskType
    lifecycle_state: ArtifactLifecycleState
    verified: bool
    checksum_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    pipeline_size_bytes: int = Field(ge=1)
    logical_locator: str | None = Field(default=None, max_length=256)
    created_at: UtcDatetime
    report_reference: ArtifactReference | None = None
    verification_error: ErrorInfo | None = None
    unavailable_provenance_fields: tuple[str, ...] = ()


class ExportedPackageBundle(BaseModel):
    """Complete verified S3 package bundle ready for user download."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    artifact_id: ArtifactId
    artifact_version: str = Field(min_length=1, max_length=32)
    filename: str = Field(min_length=3, max_length=128)
    zip_bytes: bytes = Field(min_length=1)
    zip_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    manifest: ArtifactManifest
    verification: ArtifactVerificationReport
