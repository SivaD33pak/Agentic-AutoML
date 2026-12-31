"""S1–S2 Typed configuration for the local Streamlit workspace and results UI."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from agentic_automl.config import DomainSettingsBase


class UISettings(DomainSettingsBase):
    """Typed S1/S2 settings loaded under ``AGENTIC_AUTOML_UI_*``."""

    model_config = SettingsConfigDict(
        env_prefix="AGENTIC_AUTOML_UI_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
        validate_default=True,
        frozen=True,
    )

    poll_interval_seconds: float = Field(default=1.0, ge=0.5, le=10.0)
    history_page_size: int = Field(default=20, ge=5, le=100)
    max_trials_page_size: int = Field(default=50, ge=10, le=200)
    max_upload_bytes: int = Field(default=104_857_600, ge=1024, le=524_288_000)
    default_user_id: str = Field(default="default_user", min_length=1, max_length=128)
    default_project_id: str = Field(default="default_project", min_length=1, max_length=128)
