"""Domain-owned configuration settings for D4 Privacy Detection & Context Sanitization."""

from __future__ import annotations

from pydantic import Field, field_validator
from pydantic_settings import SettingsConfigDict

from agentic_automl.config import DomainSettingsBase


class PrivacySettings(DomainSettingsBase):
    """Typed D4 privacy detection, sanitization, and local-only MVP policy settings."""

    model_config = SettingsConfigDict(
        env_prefix="AGENTIC_AUTOML_PRIVACY_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
        validate_default=True,
        frozen=True,
    )

    policy_version: str = Field(default="d4-1.0", min_length=1, max_length=32)
    value_scan_row_limit: int = Field(default=500, ge=10, le=50_000)
    value_match_threshold_ratio: float = Field(default=0.20, gt=0.0, le=1.0)
    min_value_matches: int = Field(default=1, ge=1, le=1_000)
    max_representative_sample_rows: int = Field(default=5, ge=1, le=20)
    allow_representative_samples: bool = Field(default=True)
    alias_all_columns_by_default: bool = Field(default=True)
    custom_sensitive_column_patterns: tuple[str, ...] = ()
    custom_sensitive_value_regexes: tuple[str, ...] = ()
    permitted_local_hosts: tuple[str, ...] = ("127.0.0.1", "localhost", "::1")

    @field_validator("permitted_local_hosts")
    @classmethod
    def _validate_local_hosts(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        allowed = {"127.0.0.1", "localhost", "::1"}
        normalized = tuple(h.strip().lower() for h in value if h.strip())
        if not normalized:
            raise ValueError("permitted_local_hosts must not be empty")
        for host in normalized:
            if host not in allowed:
                raise ValueError(
                    f"Non-loopback host '{host}' is forbidden in D4 local-only MVP policy"
                )
        return normalized
