"""E1–E3 Domain settings for experiment memory, retrieval, and experience planning."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from agentic_automl.config import DomainSettingsBase


class MemorySettings(DomainSettingsBase):
    """Typed E1–E3 settings for SQLite experiment history, retrieval, and planning."""

    model_config = SettingsConfigDict(
        env_prefix="AGENTIC_AUTOML_MEMORY_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
        validate_default=True,
        frozen=True,
    )

    # E1 persistence
    db_filename: str = Field(default="experiments.sqlite3", min_length=3, max_length=128)
    sqlite_busy_timeout_ms: int = Field(default=5000, ge=100, le=60_000)
    default_query_limit: int = Field(default=50, ge=1, le=500)

    # E2 retrieval & extraction
    e2_max_retrieved_cases: int = Field(default=5, ge=1, le=50)
    e2_min_relevance_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    e2_weak_match_ceiling: float = Field(default=0.45, ge=0.0, le=1.0)
    e2_pattern_min_support: int = Field(default=2, ge=2, le=20)

    # E3 applicability & ablation controls
    e3_strong_applicability_threshold: float = Field(default=0.72, ge=0.0, le=1.0)
    e3_cautious_applicability_threshold: float = Field(default=0.40, ge=0.0, le=1.0)
    e3_max_hints_for_a2: int = Field(default=5, ge=1, le=20)
    e3_max_signals_for_a3: int = Field(default=5, ge=1, le=20)
    e3_enable_experience_planning: bool = True
    e3_enable_generation_hints: bool = True
    e3_enable_prioritization_signals: bool = True
    e3_include_failure_knowledge: bool = True
