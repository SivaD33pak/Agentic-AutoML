"""Domain-owned configuration settings for D1 Dataset Intake & Lifecycle."""

from __future__ import annotations

from pydantic import Field, field_validator
from pydantic_settings import SettingsConfigDict

from agentic_automl.config import DomainSettingsBase


class DataIntakeSettings(DomainSettingsBase):
    """Typed D1 intake, CSV parsing detection, and structural resource limits."""

    model_config = SettingsConfigDict(
        env_prefix="AGENTIC_AUTOML_DATA_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
        validate_default=True,
        frozen=True,
    )

    max_file_size_bytes: int = Field(default=100 * 1024 * 1024, ge=1, le=2 * 1024 * 1024 * 1024)
    max_rows: int = Field(default=500_000, ge=1, le=10_000_000)
    max_columns: int = Field(default=1_000, ge=1, le=50_000)
    allowed_extensions: tuple[str, ...] = Field(default=(".csv",))
    supported_encodings: tuple[str, ...] = Field(
        default=("utf-8-sig", "utf-8", "cp1252", "latin-1")
    )
    candidate_delimiters: tuple[str, ...] = Field(default=(",", ";", "\t", "|"))
    preview_row_limit: int = Field(default=5, ge=1, le=50)
    detection_sample_bytes: int = Field(default=64 * 1024, ge=256, le=1024 * 1024)
    detection_confidence_threshold: float = Field(default=0.80, gt=0.0, le=1.0)
    allow_external_local_paths: bool = Field(default=True)

    @field_validator("allowed_extensions")
    @classmethod
    def _validate_extensions(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("allowed_extensions must not be empty")
        normalized: list[str] = []
        for ext in value:
            cleaned = ext.strip().lower()
            if not cleaned.startswith(".") or len(cleaned) < 2:
                raise ValueError(f"Invalid extension '{ext}'; extensions must start with '.'")
            normalized.append(cleaned)
        return tuple(normalized)

    @field_validator("candidate_delimiters")
    @classmethod
    def _validate_delimiters(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("candidate_delimiters must not be empty")
        for delim in value:
            if len(delim) != 1 or delim in {"\n", "\r", '"'}:
                raise ValueError("Each candidate delimiter must be a single non-newline character")
        return value
