"""M1 Model Training & Validation configuration settings."""

from __future__ import annotations

from pydantic import Field, model_validator
from pydantic_settings import SettingsConfigDict

from agentic_automl.config import DomainSettingsBase


class TrainingSettings(DomainSettingsBase):
    """F1-composed settings for M1 leakage-safe training and validation."""

    model_config = SettingsConfigDict(
        env_prefix="AGENTIC_AUTOML_TRAINING_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
        validate_default=True,
        frozen=True,
    )

    default_test_size: float = Field(default=0.2, gt=0.05, le=0.5)
    holdout_val_size: float = Field(default=0.2, gt=0.05, le=0.5)
    cv_row_threshold: int = Field(default=5000, ge=20, le=1_000_000)
    default_cv_folds: int = Field(default=5, ge=2, le=20)
    min_rows_per_class_for_stratified_cv: int = Field(default=5, ge=2, le=50)
    overfit_gap_warning_threshold: float = Field(default=0.15, gt=0.0, le=1.0)
    poor_performance_classification_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
    poor_performance_regression_r2_threshold: float = Field(default=0.0, ge=-10.0, le=1.0)
    imbalanced_minority_ratio_threshold: float = Field(default=0.25, gt=0.0, le=0.5)
    default_random_seed: int = Field(default=42, ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def _validate_thresholds(self) -> TrainingSettings:
        if self.default_test_size + self.holdout_val_size >= 0.9:
            raise ValueError("default_test_size + holdout_val_size must be < 0.9")
        return self
