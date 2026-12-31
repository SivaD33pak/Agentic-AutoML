"""Tests for E3.3 — Experience-Aware Prioritisation (A3) & Revision Context (A4) (XIV-127)."""

from __future__ import annotations

import pytest

from agentic_automl.agents import (
    AdaptiveCandidateSelector,
    ExperimentPlanner,
    PlanGenerationRequest,
    PlanningContext,
)
from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.memory import (
    EvaluationStage,
    ExperienceAwarePlanner,
    ExperimentFailureRecord,
    ExperimentMetricRecord,
    ExperimentRepository,
    ExperimentRunRecord,
    ExperimentTrialRecord,
    FailureCategory,
    SafeDatasetDescriptor,
    compute_a3_signal_deltas,
)
from agentic_automl.privacy import PrivacyController


@pytest.mark.unit
def test_e3_signals_influence_a3_and_inform_a4_without_overriding_budgets(
    isolated_workspace: ManagedWorkspace,
) -> None:
    d1 = DatasetManager(isolated_workspace)
    rows = ["x1,x2,y"] + [f"{i * 0.5},{i % 4},{i % 2}" for i in range(30)]
    intake = d1.ingest_bytes(
        "\n".join(rows).encode("utf-8"), filename="e33.csv", dataset_name="e33"
    )
    ver = intake.version_record
    assert ver is not None

    profile = DatasetProfiler().profile_dataset(
        d1, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="y"
    )
    user_req = build_normalized_request(
        request_id="req_e33_001",
        version_record=ver,
        objective_original="Classify y",
        target_column="y",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(user_req, profile)
    priv = PrivacyController(isolated_workspace, d1).assess_and_sanitize(
        dataset_id=ver.dataset_id, version_id=ver.version_id, profile=profile
    )

    repo = ExperimentRepository(isolated_workspace)
    try:
        desc = SafeDatasetDescriptor.from_dataset_profile(profile)
        # Historical runs: clf_decision_tree succeeded twice; clf_svc failed once
        for idx, rid in enumerate(("run_s1", "run_s2"), start=1):
            repo.create_run(
                ExperimentRunRecord(
                    run_id=rid,
                    correlation_id=f"corr_{idx}",
                    request_id=f"req_{idx}",
                    task_type="binary_classification",
                    objective_sanitized="Classify y",
                    primary_metric="f1",
                    lifecycle_status="COMPLETED",
                    dataset_descriptor=desc,
                )
            )
            repo.record_trial(
                ExperimentTrialRecord(
                    trial_record_id=f"trl_dt_{idx}",
                    run_id=rid,
                    experiment_id=f"exp_dt_{idx}",
                    candidate_id="cand_01",
                    estimator_id="clf_decision_tree",
                    status="succeeded",
                )
            )
            repo.record_metric(
                ExperimentMetricRecord(
                    metric_id=f"met_dt_{idx}",
                    run_id=rid,
                    trial_id=f"trl_dt_{idx}",
                    experiment_id=f"exp_dt_{idx}",
                    candidate_id="cand_01",
                    dataset_id=desc.dataset_id,
                    dataset_version=desc.dataset_version,
                    metric_name="f1",
                    metric_value=0.87,
                    direction="maximize",
                    evaluation_stage=EvaluationStage.CROSS_VALIDATION,
                    split_identity="split_01",
                    evaluation_protocol="stratified_kfold",
                    estimator_id="clf_decision_tree",
                )
            )

        repo.record_failure(
            ExperimentFailureRecord(
                failure_id="fail_svc_1",
                run_id="run_s1",
                candidate_id="cand_02",
                failure_category=FailureCategory.RESOURCE,
                estimator_id="clf_svc",
                diagnostic_summary="Kernel SVM exceeded memory/time under large fold.",
            )
        )

        e3 = ExperienceAwarePlanner(repository=repo)
        bundle = e3.build_planning_bundle(
            run_id="run_cur_e33",
            task_type="binary_classification",
            dataset_profile=profile,
            primary_metric="f1",
            max_budget_seconds=120.0,
        )
        assert bundle.a3_signals
        assert bundle.a4_revision_signals
        assert all(sig.never_overrides_budget is True for sig in bundle.a3_signals)
        assert all(-0.08 <= sig.suggested_priority_delta <= 0.08 for sig in bundle.a3_signals)

        # Generate plans & pass E3 deltas to A3 selector
        planner = ExperimentPlanner()
        ctx = PlanningContext(
            user_request=user_req,
            dataset_profile=profile,
            task_assessment=task,
            privacy_assessment=priv,
            experience_refs=bundle.a2_advisory_refs,
        )
        handoff = planner.generate_plans(
            ctx,
            PlanGenerationRequest(
                run_id="run_cur_e33",
                request_id=user_req.request_id,
                correlation_id="corr_e33",
                authorized_allowance=3,
                a1_approval_id="appr_e33",
            ),
        )
        deltas = compute_a3_signal_deltas(handoff.valid_plans, bundle.a3_signals)
        selector = AdaptiveCandidateSelector()
        sel = selector.select_candidates(
            run_id="run_cur_e33",
            correlation_id="corr_e33",
            handoff=handoff,
            dataset_profile=profile,
            task_assessment=task,
            a1_max_candidates=2,
            remaining_run_seconds=60.0,
            remaining_trials=6,
            experience_signal_deltas=deltas,
        )
        # A1/A3 budgets remain strictly respected
        assert len(sel.selected_plans) <= 2
        assert sum(a.max_trials for a in sel.allocations) <= 6
        assert any(p.experience_advisory_score > 0.0 for p in sel.priorities)
    finally:
        repo.close()
