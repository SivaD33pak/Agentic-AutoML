"""Tests for F1.2 — Typed shared configuration and domain settings composition (XIV-6)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import Field, SecretStr
from pydantic_settings import SettingsConfigDict

from agentic_automl.config import (
    REDACTED_VALUE,
    AppEnvironment,
    ConfigurationError,
    DomainSettingsBase,
    LogFormat,
    LogLevel,
    SettingsRegistry,
    create_test_settings,
    load_app_settings,
    load_composed_settings,
)


class SampleDomainSettings(DomainSettingsBase):
    model_config = SettingsConfigDict(
        env_prefix="F1TEST_SAMPLE_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
        validate_default=True,
        frozen=True,
    )

    timeout_seconds: int = Field(default=30, ge=1)
    required_mode: str = Field(..., min_length=1)
    api_token: SecretStr = Field(default=SecretStr("default-secret-value"))
    password: str = Field(default="plain-password-value")


class SiblingDomainSettings(DomainSettingsBase):
    model_config = SettingsConfigDict(
        env_prefix="F1TEST_SIBLING_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
        validate_default=True,
        frozen=True,
    )

    max_workers: int = Field(default=2, ge=1)


def test_precedence_os_env_overrides_dotenv_overrides_defaults(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    env_file = tmp_path / ".env"
    isolated_root = tmp_path / "dotenv_ws"
    env_file.write_text(
        "\n".join(
            [
                f"AGENTIC_AUTOML_WORKSPACE_ROOT={isolated_root}",
                "AGENTIC_AUTOML_LOG_LEVEL=WARNING",
                "AGENTIC_AUTOML_RANDOM_SEED=7",
                "F1TEST_SAMPLE_TIMEOUT_SECONDS=60",
                "F1TEST_SAMPLE_REQUIRED_MODE=dotenv-mode",
                "F1TEST_SIBLING_MAX_WORKERS=4",
            ]
        ),
        encoding="utf-8",
    )

    # Clear fixture env vars to verify defaults + .env behavior without fixture interference.
    monkeypatch.delenv("AGENTIC_AUTOML_ENVIRONMENT", raising=False)
    monkeypatch.delenv("AGENTIC_AUTOML_WORKSPACE_ROOT", raising=False)

    composed_from_dotenv = load_composed_settings(
        {"sample": SampleDomainSettings, "sibling": SiblingDomainSettings},
        env_file=env_file,
    )
    assert composed_from_dotenv.app.environment == AppEnvironment.DEVELOPMENT
    assert composed_from_dotenv.app.log_level == LogLevel.WARNING
    assert composed_from_dotenv.app.random_seed == 7
    assert composed_from_dotenv.app.log_format == LogFormat.TEXT  # default
    assert composed_from_dotenv.get_domain("sample", SampleDomainSettings).timeout_seconds == 60
    assert (
        composed_from_dotenv.get_domain("sample", SampleDomainSettings).required_mode
        == "dotenv-mode"
    )
    assert composed_from_dotenv.get_domain("sibling", SiblingDomainSettings).max_workers == 4

    # OS environment variables must override .env and defaults.
    monkeypatch.setenv("AGENTIC_AUTOML_LOG_LEVEL", "ERROR")
    monkeypatch.setenv("F1TEST_SAMPLE_TIMEOUT_SECONDS", "120")

    composed_from_os = load_composed_settings(
        {"sample": SampleDomainSettings, "sibling": SiblingDomainSettings},
        env_file=env_file,
    )
    assert composed_from_os.app.log_level == LogLevel.ERROR
    assert composed_from_os.get_domain("sample", SampleDomainSettings).timeout_seconds == 120


def test_invalid_and_missing_values_raise_actionable_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError) as exc_info:
        load_app_settings(
            env_file=None,
            environment=AppEnvironment.TESTING,
            overrides={"workspace_root": tmp_path / "ws", "log_level": "NOT_A_LEVEL"},
        )
    assert "log_level" in str(exc_info.value)

    with pytest.raises(ConfigurationError) as seed_exc:
        load_app_settings(
            env_file=None,
            environment=AppEnvironment.TESTING,
            overrides={"workspace_root": tmp_path / "ws", "random_seed": -5},
        )
    assert "random_seed" in str(seed_exc.value)

    with pytest.raises(ConfigurationError) as file_exc:
        load_app_settings(
            env_file=None,
            environment=AppEnvironment.TESTING,
            overrides={"workspace_root": tmp_path / "ws", "log_file_name": "../escape.log"},
        )
    assert "log_file_name" in str(file_exc.value)

    with pytest.raises(ConfigurationError) as domain_exc:
        create_test_settings(tmp_path, domain_models={"sample": SampleDomainSettings})
    assert "domain 'sample'" in str(domain_exc.value)
    assert "required_mode" in str(domain_exc.value)


def test_testing_environment_rejects_default_dev_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AGENTIC_AUTOML_WORKSPACE_ROOT", raising=False)
    with pytest.raises(ConfigurationError) as exc_info:
        load_app_settings(env_file=None, environment=AppEnvironment.TESTING)
    assert "default development workspace" in str(exc_info.value).lower()


def test_testing_mode_ignores_local_dotenv_by_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("AGENTIC_AUTOML_RANDOM_SEED=999\n", encoding="utf-8")

    settings = load_app_settings()
    assert settings.environment == AppEnvironment.TESTING
    assert settings.random_seed == 42


def test_secrets_are_redacted_in_repr_str_snapshot_and_validation_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    secret_token = "super-secret-token-xyz"
    secret_pw = "super-secret-pw-123"
    monkeypatch.setenv("F1TEST_SAMPLE_REQUIRED_MODE", "ok")
    monkeypatch.setenv("F1TEST_SAMPLE_API_TOKEN", secret_token)
    monkeypatch.setenv("F1TEST_SAMPLE_PASSWORD", secret_pw)

    composed = create_test_settings(tmp_path, domain_models={"sample": SampleDomainSettings})
    sample = composed.get_domain("sample", SampleDomainSettings)

    assert secret_token not in repr(sample)
    assert secret_token not in str(sample)
    assert secret_pw not in repr(sample)
    assert secret_pw not in str(sample)

    snapshot = composed.safe_snapshot()
    assert snapshot["domains"]["sample"]["api_token"] == REDACTED_VALUE
    assert snapshot["domains"]["sample"]["password"] == REDACTED_VALUE

    # Validation error on a sensitive field must omit the raw value.
    leaked_numeric_secret = 987654321
    with pytest.raises(ConfigurationError) as exc_info:
        create_test_settings(
            tmp_path,
            domain_models={"sample": SampleDomainSettings},
            domain_overrides={"sample": {"api_token": leaked_numeric_secret}},
        )
    assert str(leaked_numeric_secret) not in str(exc_info.value)
    assert "value omitted" in str(exc_info.value)


def test_settings_registry_composition_and_validation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    registry = SettingsRegistry()
    registry.register("sample", SampleDomainSettings)
    registry.register("sibling", SiblingDomainSettings)

    monkeypatch.setenv("F1TEST_SAMPLE_REQUIRED_MODE", "fast")
    composed = registry.load(
        env_file=None,
        environment=AppEnvironment.TESTING,
        app_overrides={"workspace_root": tmp_path / "ws"},
    )
    assert composed.get_domain("sample", SampleDomainSettings).required_mode == "fast"
    assert composed.get_domain("sibling", SiblingDomainSettings).max_workers == 2

    with pytest.raises(ConfigurationError):
        registry.register("sample", SiblingDomainSettings)

    with pytest.raises(ConfigurationError):
        registry.register("invalid", dict)  # type: ignore[arg-type]
