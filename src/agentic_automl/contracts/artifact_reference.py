"""Lightweight ArtifactReference contract coordinated with S3 ownership (F3.4)."""

from __future__ import annotations

import re
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agentic_automl.contracts.identifiers import (
    ArtifactId,
    CandidateId,
    ExperimentId,
    RunId,
)
from agentic_automl.contracts.metadata import (
    ContractMetadata,
    SafeMetadataMap,
    UtcDatetime,
    empty_safe_mapping,
    utc_now,
    validate_safe_logical_locator,
)

_ARTIFACT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ -]{0,127}$")
_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


class ArtifactKind(StrEnum):
    """Supported logical artifact categories referenced across workflow boundaries."""

    MODEL_PIPELINE = "model_pipeline"
    PIPELINE_SPEC = "pipeline_spec"
    REPORT_HTML = "report_html"
    REPORT_JSON = "report_json"
    DATASET_PROFILE = "dataset_profile"
    DIAGNOSTIC = "diagnostic"
    CONFIG_SNAPSHOT = "config_snapshot"
    LOG_BUNDLE = "log_bundle"
    OTHER = "other"


class ChecksumAlgorithm(StrEnum):
    """Supported artifact integrity digest algorithms."""

    SHA256 = "sha256"


class ChecksumInfo(BaseModel):
    """Integrity digest metadata for an artifact reference."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    algorithm: ChecksumAlgorithm = ChecksumAlgorithm.SHA256
    digest: str = Field(min_length=64, max_length=64)

    @field_validator("digest", mode="before")
    @classmethod
    def _normalize_digest(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("digest")
    @classmethod
    def _validate_digest(cls, value: str) -> str:
        if not _SHA256_HEX_RE.fullmatch(value):
            raise ValueError("checksum.digest must be a 64-character lowercase SHA-256 hex string")
        return value


class ArtifactReference(BaseModel):
    """Lightweight artifact reference without exposing S3 storage internals (F3.4).

    S3 owns artifact packaging, manifests, storage resolution, integrity checks, and lifecycle.
    E1 may persist references without creating duplicate binary copies.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="f3.artifact_reference")
    )
    artifact_id: ArtifactId
    kind: ArtifactKind
    logical_name: str = Field(min_length=1, max_length=128)
    artifact_version: str = Field(default="1.0")
    format_version: str | None = None
    run_id: RunId | None = None
    experiment_id: ExperimentId | None = None
    candidate_id: CandidateId | None = None
    checksum: ChecksumInfo | None = None
    logical_locator: str | None = None
    created_at: UtcDatetime = Field(default_factory=utc_now)
    extra_metadata: SafeMetadataMap = Field(default_factory=empty_safe_mapping)

    @field_validator("logical_name")
    @classmethod
    def _validate_logical_name(cls, value: str) -> str:
        if "/" in value or "\\" in value or ".." in value:
            raise ValueError("logical_name must not contain path separators or '..'")
        if not _ARTIFACT_NAME_RE.fullmatch(value):
            raise ValueError(
                "logical_name must start with [A-Za-z0-9] and contain only [A-Za-z0-9._ -]"
            )
        return value

    @field_validator("artifact_version", "format_version")
    @classmethod
    def _validate_version_fields(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _VERSION_RE.fullmatch(value):
            raise ValueError("version field must match [A-Za-z0-9][A-Za-z0-9._-]{0,63}")
        return value

    @field_validator("logical_locator")
    @classmethod
    def _validate_logical_locator(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_safe_logical_locator(value)

    @model_validator(mode="after")
    def _validate_metadata_alignment(self) -> ArtifactReference:
        if self.metadata.schema_name != "f3.artifact_reference":
            raise ValueError(
                "ArtifactReference metadata.schema_name must be 'f3.artifact_reference'"
            )
        if (
            self.metadata.run_id is not None
            and self.run_id is not None
            and self.metadata.run_id != self.run_id
        ):
            raise ValueError("ArtifactReference metadata.run_id must match run_id when both set")
        return self
