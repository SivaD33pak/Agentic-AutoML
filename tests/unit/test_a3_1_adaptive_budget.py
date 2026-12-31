"""Tests for A3.1 — Adaptive Candidate Budget & Count Policy (XIV-56)."""

from __future__ import annotations

import pytest

from agentic_automl.agents import AdaptiveCandidatePolicy, AgentSettings
from agentic_automl.data import (
    ComplexityLevel,
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    UncertaintyLevel,
    build_normalized_request,
)


def _d2_d3(isolated_workspace, synthetic_classification_csv):
    dm = DatasetManager(isolated_workspace)
    intake = dm.ingest_local_path(synthetic_classification_csv)
    ver = intake.version_record
    assert ver is not None
    profile = DatasetProfiler().profile_dataset(
        dm,
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        target_column="churn",
    )
    req = build_normalized_request(
        request_id="req_a31_001",
        version_record=ver,
        objective_original="Predict churn",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, profile)
    return profile, task


@pytest.mark.unit
def test_allowance_responds_to_complexity_uncertainty_and_respects_hard_bounds(
    isolated_workspace, synthetic_classification_csv
) -> None:
    profile, task = _d2_d3(isolated_workspace, synthetic_classification_csv)
    policy = AdaptiveCandidatePolicy(AgentSettings())

    low_task = task.model_copy(
        update={
            "complexity": task.complexity.model_copy(update={"level": ComplexityLevel.LOW}),
            "uncertainty": task.uncertainty.model_copy(update={"level": UncertaintyLevel.LOW}),
        }
    )
    high_task = task.model_copy(
        update={
            "complexity": task.complexity.model_copy(update={"level": ComplexityLevel.HIGH}),
            "uncertainty": task.uncertainty.model_copy(update={"level": UncertaintyLevel.HIGH}),
        }
    )

    prop_low = policy.propose_generation_allowance(
        dataset_profile=profile,
        task_assessment=low_task,
        a1_max_candidates=5,
        remaining_run_seconds=300.0,
        remaining_llm_calls=5,
    )
    prop_high = policy.propose_generation_allowance(
        dataset_profile=profile,
        task_assessment=high_task,
        a1_max_candidates=5,
        remaining_run_seconds=300.0,
        remaining_llm_calls=5,
    )
    assert prop_low.can_proceed and prop_high.can_proceed
    assert prop_high.proposed_allowance >= prop_low.proposed_allowance
    assert prop_high.proposed_allowance <= 5

    # Clamped by A1 candidate ceiling and low remaining time.
    prop_capped = policy.propose_generation_allowance(
        dataset_profile=profile,
        task_assessment=high_task,
        a1_max_candidates=2,
        remaining_run_seconds=20.0,
        remaining_llm_calls=5,
    )
    assert prop_capped.proposed_allowance == 1

    # Insufficient remaining time returns can_proceed=False cleanly.
    prop_empty = policy.propose_generation_allowance(
        dataset_profile=profile,
        task_assessment=high_task,
        a1_max_candidates=5,
        remaining_run_seconds=2.0,
        remaining_llm_calls=5,
    )
    assert prop_empty.can_proceed is False
    assert prop_empty.proposed_allowance == 0


@pytest.mark.unit
def test_determine_candidate_count_is_deterministic_and_bounded(
    isolated_workspace, synthetic_classification_csv
) -> None:
    _, task = _d2_d3(isolated_workspace, synthetic_classification_csv)
    policy = AdaptiveCandidatePolicy()
    c1, r1 = policy.determine_candidate_count(
        valid_diverse_count=4,
        task_assessment=task,
        a1_max_candidates=3,
        remaining_run_seconds=200.0,
    )
    c2, r2 = policy.determine_candidate_count(
        valid_diverse_count=4,
        task_assessment=task,
        a1_max_candidates=3,
        remaining_run_seconds=200.0,
    )
    assert (c1, r1) == (c2, r2)
    assert 1 <= c1 <= 3

    c_zero, _ = policy.determine_candidate_count(
        valid_diverse_count=0,
        task_assessment=task,
        a1_max_candidates=3,
        remaining_run_seconds=200.0,
    )
    assert c_zero == 0
