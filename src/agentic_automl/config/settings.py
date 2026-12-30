"""Shared typed configuration loading and domain-owned settings composition (F1.2)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum, StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypeVar, overload

from pydantic import (
    Field,
    SecretBytes,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from agentic_automl.config.errors import ConfigurationError

REDACTED_VALUE = "[REDACTED]"
_SENSITIVE_NAME_TOKENS = (
    "secret",
    "token",
    "password",
    "passwd",
    "api_key",
    "apikey",
    "credential",
    "private_key",
    "auth",
)
_UNSET: Any = object()


class AppEnvironment(StrEnum):
    """Supported execution environments for the MVP."""

    DEVELOPMENT = "development"
    TESTING = "testing"


class LogLevel(StrEnum):
    """Supported standard Python logging levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class LogFormat(StrEnum):
    """Supported application log output formats."""

    TEXT = "text"
    JSON = "json"


def is_sensitive_field_name(name: str) -> bool:
    """Return True if a field name indicates credentials or sensitive secrets."""
    normalized = name.strip().lower()
    return any(token in normalized for token in _SENSITIVE_NAME_TOKENS)


def redact_value(value: Any, *, field_name: str | None = None) -> Any:
    """Return a JSON-safe, secret-redacted representation of a configuration value."""
    if isinstance(value, (SecretStr, SecretBytes)):
        return REDACTED_VALUE
    if field_name is not None and is_sensitive_field_name(field_name):
        return REDACTED_VALUE
    if isinstance(value, Mapping):
        return redact_mapping(value)
    if isinstance(value, (list, tuple, set)):
        return [redact_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    return value


def redact_mapping(data: Mapping[str, Any]) -> dict[str, Any]:
    """Return a shallow-to-deep secret-redacted copy of a mapping."""
    return {str(k): redact_value(v, field_name=str(k)) for k, v in data.items()}


class DomainSettingsBase(BaseSettings):
    """Base class for F1 and domain-owned Pydantic Settings models.

    Uses ``extra="ignore"`` so multiple domains can share a single ``.env`` file
    without rejecting settings owned by sibling domains.
    """

    model_config = SettingsConfigDict(
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
        validate_default=True,
        frozen=True,
    )

    def safe_dump(self) -> dict[str, Any]:
        """Return a JSON-safe dictionary with secret fields redacted."""
        return redact_mapping(self.model_dump(mode="python"))

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.safe_dump()!r})"

    def __str__(self) -> str:
        return self.__repr__()


class AppSettings(DomainSettingsBase):
    """Shared application-level configuration owned by F1."""

    model_config = SettingsConfigDict(
        env_prefix="AGENTIC_AUTOML_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
        validate_default=True,
        frozen=True,
    )

    app_name: str = Field(default="agentic-automl", min_length=1)
    environment: AppEnvironment = Field(default=AppEnvironment.DEVELOPMENT)
    workspace_root: Path = Field(default=Path("workspace"))
    log_level: LogLevel = Field(default=LogLevel.INFO)
    log_format: LogFormat = Field(default=LogFormat.TEXT)
    log_to_file: bool = Field(default=False)
    log_file_name: str = Field(default="application.log", min_length=1)
    random_seed: int = Field(default=42, ge=0, le=2**31 - 1)

    @field_validator("environment", mode="before")
    @classmethod
    def _normalize_environment(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("log_format", mode="before")
    @classmethod
    def _normalize_log_format(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("workspace_root", mode="before")
    @classmethod
    def _validate_workspace_root(cls, value: Any) -> Any:
        if isinstance(value, Path):
            raw = str(value)
        elif isinstance(value, str):
            raw = value
        else:
            return value

        if not raw.strip():
            raise ValueError("workspace_root must not be empty or whitespace")
        if "\x00" in raw:
            raise ValueError("workspace_root must not contain NUL bytes")
        return Path(raw.strip())

    @field_validator("log_file_name", mode="before")
    @classmethod
    def _validate_log_file_name(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("log_file_name must not be empty")
        if "\x00" in cleaned:
            raise ValueError("log_file_name must not contain NUL bytes")
        if "/" in cleaned or "\\" in cleaned or ":" in cleaned:
            raise ValueError("log_file_name must be a single filename without directory separators")
        if cleaned in {".", ".."} or ".." in cleaned:
            raise ValueError("log_file_name must not contain path traversal segments")
        return cleaned

    @model_validator(mode="after")
    def _enforce_testing_workspace_isolation(self) -> AppSettings:
        if self.environment == AppEnvironment.TESTING:
            default_dev_root = Path("workspace").resolve(strict=False)
            resolved_root = self.workspace_root.expanduser().resolve(strict=False)
            if resolved_root == default_dev_root:
                raise ValueError(
                    "Testing environment cannot use the default development workspace "
                    f"({default_dev_root}). Configure an isolated temporary path via "
                    "AGENTIC_AUTOML_WORKSPACE_ROOT or create_test_settings(tmp_path)."
                )
        return self


T = TypeVar("T", bound=DomainSettingsBase)


@dataclass(frozen=True)
class ComposedConfig:
    """Validated shared settings composed with domain-owned settings models."""

    app: AppSettings
    domains: Mapping[str, DomainSettingsBase]

    def __post_init__(self) -> None:
        object.__setattr__(self, "domains", MappingProxyType(dict(self.domains)))

    @overload
    def get_domain(self, name: str) -> DomainSettingsBase: ...

    @overload
    def get_domain(self, name: str, expected_type: type[T]) -> T: ...

    def get_domain(self, name: str, expected_type: type[T] | None = None) -> Any:
        """Retrieve a composed domain settings instance with optional type verification."""
        if name not in self.domains:
            raise ConfigurationError(
                f"Domain settings '{name}' are not registered in configuration"
            )
        instance = self.domains[name]
        if expected_type is not None and not isinstance(instance, expected_type):
            raise ConfigurationError(
                f"Domain settings '{name}' have unexpected type {type(instance).__name__}; "
                f"expected {expected_type.__name__}"
            )
        return instance

    def safe_snapshot(self) -> dict[str, Any]:
        """Return a secret-redacted configuration snapshot for downstream consumers (e.g. F3)."""
        return {
            "app": self.app.safe_dump(),
            "domains": {name: model.safe_dump() for name, model in self.domains.items()},
        }


class SettingsRegistry:
    """Lightweight registry for composing domain-owned settings models into startup config."""

    def __init__(self) -> None:
        self._models: dict[str, type[DomainSettingsBase]] = {}

    def register(self, name: str, model_cls: type[DomainSettingsBase]) -> None:
        """Register a domain settings class under a unique domain key."""
        cleaned = name.strip()
        if not cleaned:
            raise ConfigurationError("Domain settings registration name must not be empty")
        if not (isinstance(model_cls, type) and issubclass(model_cls, DomainSettingsBase)):
            raise ConfigurationError(
                f"Domain settings '{cleaned}' must subclass DomainSettingsBase"
            )
        if cleaned in self._models and self._models[cleaned] is not model_cls:
            raise ConfigurationError(
                f"Domain settings '{cleaned}' are already registered with "
                f"{self._models[cleaned].__name__}"
            )
        self._models[cleaned] = model_cls

    @property
    def models(self) -> Mapping[str, type[DomainSettingsBase]]:
        """Read-only view of registered domain settings models."""
        return MappingProxyType(self._models)

    def load(
        self,
        *,
        env_file: Path | str | None = _UNSET,
        environment: AppEnvironment | str | None = None,
        app_overrides: Mapping[str, Any] | None = None,
        domain_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> ComposedConfig:
        """Load and validate shared and all registered domain settings."""
        return load_composed_settings(
            self._models,
            env_file=env_file,
            environment=environment,
            app_overrides=app_overrides,
            domain_overrides=domain_overrides,
        )


def _read_dotenv_key(env_file: Path, target_key: str) -> str | None:
    """Read a single key from a dotenv file without mutating process environment."""
    if not env_file.is_file():
        return None
    target_lower = target_key.lower()
    found: str | None = None
    try:
        content = env_file.read_text(encoding="utf-8")
    except OSError:
        return None

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip().lower() != target_lower:
            continue
        cleaned = value.strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"'}:
            cleaned = cleaned[1:-1]
        found = cleaned
    return found


def _coerce_environment(raw: AppEnvironment | str) -> AppEnvironment:
    if isinstance(raw, AppEnvironment):
        return raw
    try:
        return AppEnvironment(raw.strip().lower())
    except ValueError as exc:
        allowed = ", ".join(item.value for item in AppEnvironment)
        raise ConfigurationError(
            "Invalid application environment",
            issues=[f"environment must be one of: {allowed}"],
        ) from exc


def _resolve_environment_and_env_file(
    explicit_env: AppEnvironment | str | None,
    env_file: Path | str | None,
) -> tuple[AppEnvironment, Path | None]:
    """Determine effective environment and dotenv path without breaking OS > .env > defaults."""
    if explicit_env is not None:
        effective_env = _coerce_environment(explicit_env)
    elif (os_env := os.environ.get("AGENTIC_AUTOML_ENVIRONMENT")) is not None and os_env.strip():
        effective_env = _coerce_environment(os_env)
    else:
        probe_path: Path | None
        if env_file is _UNSET:
            probe_path = Path(".env")
        elif env_file is None:
            probe_path = None
        else:
            probe_path = Path(env_file)

        dotenv_env = (
            _read_dotenv_key(probe_path, "AGENTIC_AUTOML_ENVIRONMENT")
            if probe_path is not None
            else None
        )
        if dotenv_env is not None and dotenv_env.strip():
            effective_env = _coerce_environment(dotenv_env)
        else:
            effective_env = AppEnvironment.DEVELOPMENT

    if env_file is _UNSET:
        resolved_env_file: Path | None = (
            None if effective_env == AppEnvironment.TESTING else Path(".env")
        )
    elif env_file is None:
        resolved_env_file = None
    else:
        resolved_env_file = Path(env_file)

    return effective_env, resolved_env_file


def _format_validation_error(exc: ValidationError, *, scope: str) -> ConfigurationError:
    issues: list[str] = []
    for err in exc.errors(include_url=False):
        loc_parts = [str(part) for part in err.get("loc", ())]
        field_path = ".".join(loc_parts) if loc_parts else "<model>"
        msg = err.get("msg", "validation failed")
        if any(is_sensitive_field_name(part) for part in loc_parts):
            issues.append(f"{field_path}: {msg} (value omitted)")
        else:
            issues.append(f"{field_path}: {msg}")
    return ConfigurationError(f"Invalid {scope} configuration", issues=issues)


def load_app_settings(
    *,
    env_file: Path | str | None = _UNSET,
    environment: AppEnvironment | str | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> AppSettings:
    """Load and validate shared F1 application settings.

    Precedence: explicit caller overrides (when supplied) > OS environment variables
    > local ``.env`` file > model defaults.
    """
    effective_env, resolved_env_file = _resolve_environment_and_env_file(environment, env_file)
    init_kwargs: dict[str, Any] = dict(overrides or {})
    if environment is not None:
        init_kwargs["environment"] = effective_env

    try:
        return AppSettings(_env_file=resolved_env_file, **init_kwargs)
    except ValidationError as exc:
        raise _format_validation_error(exc, scope="application") from exc


def load_composed_settings(
    domain_models: Mapping[str, type[DomainSettingsBase]] | None = None,
    *,
    env_file: Path | str | None = _UNSET,
    environment: AppEnvironment | str | None = None,
    app_overrides: Mapping[str, Any] | None = None,
    domain_overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> ComposedConfig:
    """Load shared F1 settings and compose validated domain-owned settings models."""
    _, resolved_env_file = _resolve_environment_and_env_file(environment, env_file)
    app_settings = load_app_settings(
        env_file=env_file,
        environment=environment,
        overrides=app_overrides,
    )

    resolved_domains: dict[str, DomainSettingsBase] = {}
    overrides_map = domain_overrides or {}
    for domain_name, model_cls in (domain_models or {}).items():
        if not (isinstance(model_cls, type) and issubclass(model_cls, DomainSettingsBase)):
            raise ConfigurationError(
                f"Domain settings '{domain_name}' must subclass DomainSettingsBase"
            )
        kwargs = dict(overrides_map.get(domain_name, {}))
        try:
            resolved_domains[domain_name] = model_cls(_env_file=resolved_env_file, **kwargs)
        except ValidationError as exc:
            raise _format_validation_error(exc, scope=f"domain '{domain_name}'") from exc

    return ComposedConfig(app=app_settings, domains=resolved_domains)


def create_test_settings(
    tmp_path: Path,
    *,
    domain_models: Mapping[str, type[DomainSettingsBase]] | None = None,
    app_overrides: Mapping[str, Any] | None = None,
    domain_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    env_file: Path | str | None = None,
) -> ComposedConfig:
    """Create an isolated testing configuration rooted under ``tmp_path / 'workspace'``."""
    merged_app_overrides: dict[str, Any] = {
        "workspace_root": tmp_path / "workspace",
        **(dict(app_overrides or {})),
    }
    return load_composed_settings(
        domain_models=domain_models,
        env_file=env_file,
        environment=AppEnvironment.TESTING,
        app_overrides=merged_app_overrides,
        domain_overrides=domain_overrides,
    )
