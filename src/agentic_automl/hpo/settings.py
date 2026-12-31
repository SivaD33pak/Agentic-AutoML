"""M2 Bounded Optuna Hyperparameter Optimization configuration settings."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from agentic_automl.config import DomainSettingsBase


class HPOSettings(DomainSettingsBase):
    """F1-composed settings for M2 bounded Optuna optimization."""

    model_config = SettingsConfigDict(
        env_prefix="AGENTIC_AUTOML_HPO_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
        validate_default=True,
        frozen=True,
    )

    default_max_trials: int = Field(default=15, ge=1, le=200)
    default_total_timeout_seconds: float = Field(default=300.0, gt=0.0, le=7200.0)
    default_per_trial_timeout_seconds: float = Field(default=60.0, gt=0.0, le=1800.0)
    default_sampler: str = Field(default="tpe", pattern=r"^(tpe|random)$")
    enable_pruning_by_default: bool = False
    default_random_seed: int = Field(default=42, ge=0, le=2**31 - 1)
