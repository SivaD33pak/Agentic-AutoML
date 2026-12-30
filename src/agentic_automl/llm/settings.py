"""Validated F2 Local LLM Runtime settings composed with F1 configuration (F2.1 / XIV-10)."""

from __future__ import annotations

from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import Field, field_validator, model_validator
from pydantic_settings import SettingsConfigDict

from agentic_automl.config import DomainSettingsBase

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class LLMSettings(DomainSettingsBase):
    """F2-owned configuration for local Ollama inference, bounds, and readiness."""

    model_config = SettingsConfigDict(
        env_prefix="AGENTIC_AUTOML_LLM_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
        validate_default=True,
        frozen=True,
    )

    provider: Literal["ollama"] = "ollama"
    endpoint: str = Field(default="http://127.0.0.1:11434")
    # Initial MVP candidate pending compatibility and target-hardware benchmarking.
    model_name: str = Field(default="qwen2.5:3b", min_length=1, max_length=128)

    connect_timeout_seconds: float = Field(default=3.0, gt=0.0, le=30.0)
    inference_timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)
    readiness_timeout_seconds: float = Field(default=2.0, gt=0.0, le=15.0)
    readiness_cache_ttl_seconds: float = Field(default=30.0, ge=0.0, le=300.0)

    max_retries: int = Field(default=1, ge=0, le=1)
    retry_backoff_seconds: float = Field(default=0.5, ge=0.0, le=10.0)

    max_concurrent_requests: int = Field(default=1, ge=1, le=8)
    max_queue_size: int = Field(default=4, ge=0, le=64)
    queue_wait_timeout_seconds: float = Field(default=10.0, gt=0.0, le=300.0)

    context_window_tokens: int = Field(default=8192, ge=512, le=131072)
    chars_per_token_estimate: float = Field(default=4.0, ge=1.0, le=8.0)

    default_temperature: float = Field(default=0.2, ge=0.0, le=1.0)
    min_temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    max_temperature: float = Field(default=1.0, ge=0.0, le=2.0)

    default_max_output_tokens: int = Field(default=1024, ge=16, le=8192)
    max_output_tokens_limit: int = Field(default=4096, ge=16, le=16384)

    default_top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    default_seed: int | None = Field(default=42, ge=0, le=2**31 - 1)

    @field_validator("endpoint", mode="before")
    @classmethod
    def _validate_loopback_endpoint(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("endpoint must be a URL string")
        cleaned = value.strip().rstrip("/")
        if not cleaned:
            raise ValueError("endpoint must not be empty")

        parsed = urlparse(cleaned)
        if parsed.scheme.lower() not in {"http", "https"}:
            raise ValueError("endpoint scheme must be 'http' or 'https'")
        if parsed.username or parsed.password:
            raise ValueError("endpoint must not embed credentials")
        if parsed.query or parsed.fragment:
            raise ValueError("endpoint must not contain query parameters or fragments")
        host = (parsed.hostname or "").lower()
        if host not in _LOOPBACK_HOSTS:
            raise ValueError(
                "MVP local LLM endpoint must bind to loopback only "
                f"(127.0.0.1, localhost, or ::1); got '{host or '<missing>'}'"
            )
        return cleaned

    @field_validator("model_name")
    @classmethod
    def _validate_model_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("model_name must not be empty")
        if any(ch.isspace() for ch in cleaned):
            raise ValueError("model_name must not contain whitespace")
        return cleaned

    @model_validator(mode="after")
    def _validate_generation_bounds(self) -> LLMSettings:
        if self.min_temperature > self.max_temperature:
            raise ValueError("min_temperature must be <= max_temperature")
        if not (self.min_temperature <= self.default_temperature <= self.max_temperature):
            raise ValueError(
                "default_temperature must fall within [min_temperature, max_temperature]"
            )
        if self.default_max_output_tokens > self.max_output_tokens_limit:
            raise ValueError("default_max_output_tokens must be <= max_output_tokens_limit")
        if self.default_max_output_tokens >= self.context_window_tokens:
            raise ValueError("default_max_output_tokens must be < context_window_tokens")
        return self
