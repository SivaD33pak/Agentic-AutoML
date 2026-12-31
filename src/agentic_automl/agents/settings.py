"""Domain-owned typed settings for Section 04 (A1–A4 Agentic Orchestration)."""

from __future__ import annotations

from pydantic import Field, model_validator
from pydantic_settings import SettingsConfigDict

from agentic_automl.config import DomainSettingsBase


class AgentSettings(DomainSettingsBase):
    """Typed configurable defaults for A1 orchestration, A2 planning, A3 selection, and A4."""

    model_config = SettingsConfigDict(
        env_prefix="AGENTIC_AUTOML_AGENTS_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
        validate_default=True,
        frozen=True,
    )

    # A1 — Authoritative orchestration, concurrency, deadlines, retries & budgets
    a1_default_run_timeout_seconds: float = Field(default=600.0, gt=0.0, le=86_400.0)
    a1_default_task_timeout_seconds: float = Field(default=120.0, gt=0.0, le=3_600.0)
    a1_max_concurrent_tasks: int = Field(default=2, ge=1, le=16)
    a1_max_transient_retries: int = Field(default=1, ge=0, le=5)
    a1_max_corrective_attempts: int = Field(default=2, ge=0, le=5)
    a1_max_candidates: int = Field(default=5, ge=1, le=25)
    a1_max_total_experiments: int = Field(default=20, ge=1, le=200)
    a1_max_llm_calls: int = Field(default=12, ge=1, le=100)
    a1_max_llm_tokens: int = Field(default=65_536, ge=256, le=2_000_000)
    a1_max_revisions: int = Field(default=3, ge=0, le=10)
    a1_cancellation_cleanup_timeout_seconds: float = Field(default=10.0, gt=0.0, le=300.0)

    # A2 — Experiment Plan Generation
    a2_plan_schema_version: str = Field(default="1.0", min_length=1, max_length=32)
    a2_max_correction_attempts: int = Field(default=2, ge=0, le=5)
    a2_max_plans_per_request: int = Field(default=6, ge=1, le=16)
    a2_prompt_max_chars: int = Field(default=24_000, ge=1000, le=200_000)

    # A3 — Adaptive Planning & Candidate Selection (Option A)
    a3_policy_version: str = Field(default="a3-1.0", min_length=1, max_length=32)
    a3_min_candidates: int = Field(default=1, ge=1, le=10)
    a3_max_candidates: int = Field(default=5, ge=1, le=20)
    a3_low_complexity_allowance: int = Field(default=2, ge=1, le=10)
    a3_medium_complexity_allowance: int = Field(default=3, ge=1, le=12)
    a3_high_complexity_allowance: int = Field(default=4, ge=1, le=16)
    a3_uncertainty_bonus: int = Field(default=1, ge=0, le=4)
    a3_near_duplicate_threshold: float = Field(default=0.85, ge=0.5, le=1.0)
    a3_max_top_ups: int = Field(default=1, ge=0, le=1)
    a3_min_seconds_per_candidate: float = Field(default=15.0, gt=0.0, le=600.0)
    a3_default_trials_per_candidate: int = Field(default=5, ge=1, le=100)

    # A4 — Feedback-Driven Planning & Revision
    a4_policy_version: str = Field(default="a4-1.0", min_length=1, max_length=32)
    a4_max_revisions_per_candidate: int = Field(default=2, ge=0, le=5)
    a4_overfit_gap_refine_threshold: float = Field(default=0.12, gt=0.0, le=1.0)
    a4_enable_llm_diagnosis: bool = Field(default=False)

    @model_validator(mode="after")
    def _validate_agent_settings(self) -> AgentSettings:
        if self.a3_min_candidates > self.a3_max_candidates:
            raise ValueError("a3_min_candidates must be <= a3_max_candidates")
        if self.a1_default_task_timeout_seconds > self.a1_default_run_timeout_seconds:
            raise ValueError(
                "a1_default_task_timeout_seconds must not exceed a1_default_run_timeout_seconds"
            )
        return self
