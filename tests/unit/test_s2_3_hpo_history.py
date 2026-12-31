"""Tests for S2.3 — HPO Trials & Experiment History Visualization (XIV-138)."""

from __future__ import annotations

import pytest

from agentic_automl.contracts import DatasetReference, ErrorCategory, ErrorInfo
from agentic_automl.hpo import (
    CandidateSearchSpace,
    HPOBudget,
    HPOSummaryResult,
    HPOTrialRecord,
    PrunerKind,
    SamplerKind,
    TrialOutcomeStatus,
)
from agentic_automl.training import MetricDirection
from agentic_automl.ui import build_results_dashboard


@pytest.mark.unit
def test_s2_3_hpo_mixed_outcomes_missing_values_and_pagination() -> None:
    ds_ref = DatasetReference(
        dataset_id="ds_s23",
        dataset_version="v1",
        fingerprint_sha256="a" * 64,
        row_count=50,
        column_count=4,
    )
    trials = []
    statuses = [
        TrialOutcomeStatus.COMPLETED,
        TrialOutcomeStatus.PRUNED,
        TrialOutcomeStatus.FAILED,
        TrialOutcomeStatus.TIMED_OUT,
        TrialOutcomeStatus.CANCELLED,
        TrialOutcomeStatus.COMPLETED,
    ]
    for idx, st_val in enumerate(statuses):
        has_obj = st_val == TrialOutcomeStatus.COMPLETED
        trials.append(
            HPOTrialRecord(
                trial_number=idx,
                trial_candidate_id=f"cand_t{idx}",
                config_hash=f"{idx}" * 64,
                params={"C": 0.1 * (idx + 1)},
                status=st_val,
                objective_value=(0.75 + idx * 0.02) if has_obj else None,
                duration_seconds=0.1 * (idx + 1),
                error=(
                    ErrorInfo(
                        code="M2.TRIAL_FAIL",
                        category=ErrorCategory.EXECUTION,
                        message="Trial failed",
                        producer="M2",
                    )
                    if st_val == TrialOutcomeStatus.FAILED
                    else None
                ),
            )
        )

    summary = HPOSummaryResult(
        study_name="study_s23",
        run_id="run_s23",
        experiment_id="exp_s23",
        base_candidate_id="cand_base_s23",
        correlation_id="corr_s23",
        dataset_reference=ds_ref,
        estimator_id="clf_logistic_regression",
        primary_metric="f1",
        direction=MetricDirection.MAXIMIZE,
        sampler=SamplerKind.TPE,
        pruner_requested=PrunerKind.MEDIAN,
        random_seed=42,
        search_space=CandidateSearchSpace(
            base_candidate_id="cand_base_s23",
            estimator_id="clf_logistic_regression",
            registry_version="p1-1.0",
        ),
        total_trials_run=6,
        completed_count=2,
        failed_count=1,
        pruned_count=1,
        timed_out_count=1,
        cancelled_count=1,
        trials=tuple(trials),
        budget_requested=HPOBudget(max_trials=10, total_timeout_seconds=120.0),
    )

    page1 = build_results_dashboard(
        run_id="run_s23",
        hpo_summaries=[summary],
        trials_offset=0,
        trials_limit=2,
    )
    hh1 = page1.hpo_history
    assert hh1.hpo_available is True
    assert hh1.total_trials == 6
    assert len(hh1.trials_page) == 2
    assert hh1.has_more is True
    assert hh1.status_counts["pruned"] == 1
    assert hh1.status_counts["failed"] == 1
    assert hh1.status_counts["timed_out"] == 1
    assert hh1.status_counts["cancelled"] == 1
    # Trajectory only plots actual recorded non-null objectives (2 points, not 6 interpolated)
    assert len(hh1.objective_trajectory_points) == 2
    assert any("never interpolated" in n for n in hh1.missing_data_notices)

    page2 = build_results_dashboard(
        run_id="run_s23",
        hpo_summaries=[summary],
        trials_offset=2,
        trials_limit=4,
    )
    assert page2.hpo_history.trials_page[0].objective_value is None
    assert page2.hpo_history.trials_page[0].objective_display == "Unavailable"
    assert page2.hpo_history.has_more is False
