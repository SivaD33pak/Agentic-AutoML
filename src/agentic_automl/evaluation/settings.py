"""M3 & M4 Evaluation, Selection, Reliability & Explainability configuration settings."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from agentic_automl.config import DomainSettingsBase


class EvaluationSettings(DomainSettingsBase):
    """F1-composed settings for M3 selection and M4 reliability/explainability."""

    model_config = SettingsConfigDict(
        env_prefix="AGENTIC_AUTOML_EVALUATION_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
        validate_default=True,
        frozen=True,
    )

    tie_epsilon: float = Field(default=1e-9, ge=0.0, le=1e-2)
    max_perturbation_rows: int = Field(default=500, ge=10, le=10_000)
    perturbation_degradation_warning_threshold: float = Field(default=0.10, gt=0.0, le=1.0)
    perturbation_degradation_fail_threshold: float = Field(default=0.30, gt=0.0, le=1.0)
    bootstrap_resamples: int = Field(default=20, ge=5, le=200)
    calibration_n_bins: int = Field(default=10, ge=2, le=50)
    ece_warning_threshold: float = Field(default=0.15, gt=0.0, le=1.0)
    max_shap_background_samples: int = Field(default=50, ge=5, le=500)
    max_shap_explain_samples: int = Field(default=50, ge=5, le=500)
    shap_kernel_nsamples: int = Field(default=64, ge=16, le=500)
    max_local_explanations: int = Field(default=5, ge=1, le=20)
    max_assessment_seconds: float = Field(default=60.0, gt=1.0, le=600.0)
    default_random_seed: int = Field(default=42, ge=0, le=2**31 - 1)
