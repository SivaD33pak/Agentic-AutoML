"""M5 Traceable HTML & JSON Results Reporting configuration settings."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from agentic_automl.config import DomainSettingsBase


class ReportingSettings(DomainSettingsBase):
    """F1-composed settings for M5 deterministic results reporting."""

    model_config = SettingsConfigDict(
        env_prefix="AGENTIC_AUTOML_REPORTING_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
        validate_default=True,
        frozen=True,
    )

    schema_version: str = Field(default="m5-1.0", min_length=1, max_length=32)
    template_version: str = Field(default="html-1.0", min_length=1, max_length=32)
    enable_llm_narrative: bool = False
    max_html_bytes: int = Field(default=2_097_152, ge=16_384, le=16_777_216)
    max_explanation_features: int = Field(default=20, ge=1, le=100)
    max_local_explanations: int = Field(default=5, ge=1, le=20)
