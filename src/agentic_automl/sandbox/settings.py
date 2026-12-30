"""P4 Sandbox configuration settings and explicit Docker isolation limitations."""

from __future__ import annotations

from typing import Any

from pydantic import Field, field_validator
from pydantic_settings import SettingsConfigDict

from agentic_automl.config import DomainSettingsBase

DOCKER_LIMITATIONS_NOTICE = (
    "Docker container isolation shares the host OS kernel and provides practical local "
    "process, filesystem, network, and resource containment for structured P1-P3 artifacts; "
    "it is NOT an absolute security boundary or certification for hostile multi-tenant workloads."
)


class SandboxSettings(DomainSettingsBase):
    """F1-composed settings for P4 controlled Docker execution (extra='ignore')."""

    model_config = SettingsConfigDict(
        env_prefix="AGENTIC_AUTOML_SANDBOX_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
        validate_default=True,
        frozen=True,
    )

    approved_image: str = Field(
        default="agentic-automl-sandbox:latest",
        min_length=3,
        max_length=256,
    )
    approved_image_allowlist: tuple[str, ...] = ("agentic-automl-sandbox:latest",)
    network_mode: str = Field(default="none", min_length=1, max_length=32)
    non_root_user: str = Field(default="10001:10001", min_length=1, max_length=64)
    read_only_root_fs: bool = True
    drop_all_capabilities: bool = True
    no_new_privileges: bool = True
    default_cpu_limit: float = Field(default=1.0, gt=0.0, le=64.0)
    default_memory_mb: int = Field(default=1024, ge=128, le=131_072)
    default_disk_mb: int = Field(default=256, ge=32, le=65_536)
    default_pids_limit: int = Field(default=64, ge=8, le=4096)
    default_timeout_seconds: float = Field(default=120.0, gt=0.0, le=3600.0)
    max_stdout_bytes: int = Field(default=16_384, ge=512, le=262_144)
    max_stderr_bytes: int = Field(default=16_384, ge=512, le=262_144)
    docker_binary: str = Field(default="docker", min_length=1, max_length=256)
    cleanup_timeout_seconds: float = Field(default=15.0, gt=0.0, le=120.0)

    @field_validator("network_mode")
    @classmethod
    def _enforce_disabled_network(cls, value: Any) -> str:
        cleaned = str(value).strip().lower()
        if cleaned != "none":
            raise ValueError("MVP P4 sandbox requires network_mode='none' (network disabled)")
        return cleaned

    @field_validator("non_root_user")
    @classmethod
    def _enforce_non_root_user(cls, value: Any) -> str:
        cleaned = str(value).strip()
        if not cleaned or cleaned in {"0", "0:0", "root", "root:root"}:
            raise ValueError("Sandbox execution must run as a non-root user")
        return cleaned
