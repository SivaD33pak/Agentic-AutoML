"""S3 Typed configuration for model and pipeline artifact management."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from agentic_automl.config import DomainSettingsBase


class ArtifactSettings(DomainSettingsBase):
    """Typed S3 settings loaded under ``AGENTIC_AUTOML_ARTIFACTS_*``."""

    model_config = SettingsConfigDict(
        env_prefix="AGENTIC_AUTOML_ARTIFACTS_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
        validate_default=True,
        frozen=True,
    )

    max_pipeline_bytes: int = Field(default=250 * 1024 * 1024, ge=1024, le=2_000_000_000)
    smoke_test_timeout_seconds: float = Field(default=10.0, gt=0.1, le=120.0)
    smoke_test_rows: int = Field(default=2, ge=1, le=20)
    max_export_zip_bytes: int = Field(default=300 * 1024 * 1024, ge=2048, le=2_500_000_000)
