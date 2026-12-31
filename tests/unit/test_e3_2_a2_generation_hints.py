"""Tests for E3.2 — Experience-Guided Candidate Generation Hints to A2 (XIV-126)."""

from __future__ import annotations

import pytest

from agentic_automl.agents import (
    AgentSettings,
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
    ExperimentMetricRecord,
    ExperimentPlanRecord,
    ExperimentRepository,
    ExperimentRunRecord,
    ExperimentTrialRecord,
    SafeDatasetDescriptor,
)
from agentic_automl.privacy import PrivacyController


@pytest.mark.unit
def test_e3_provides_bounded_a2_hints_without_collapsing_diversity(
    isolated_workspace: ManagedWorkspace,
) -> None:
    d1 = DatasetManager(isolated_workspace)
    rows = ["f1,f2,cat,churn"]
    for i in range(30):
        rows.append(f"{i * 1.1},{i % 5},{'a' if i % 2 == 0 else 'b'},{i % 2}")
    intake = d1.ingest_bytes(
        "\n".join(rows).encode("utf-8"), filename="e32.csv", dataset_name="e32"
    )
    ver = intake.version_record
    assert ver is not None

    profile = DatasetProfiler().profile_dataset(
        d1, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="churn"
    )
    user_req = build_normalized_request(
        request_id="req_e32_001",
        version_record=ver,
        objective_original="Predict churn maximizing f1",
        target_column="churn",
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
        for idx, rid in enumerate(("run_hist_1", "run_hist_2"), start=1):
            repo.create_run(
                ExperimentRunRecord(
                    run_id=rid,
                    correlation_id=f"corr_{idx}",
                    request_id=f"req_{idx}",
                    task_type="binary_classification",
                    objective_sanitized="Predict churn",
                    primary_metric="f1",
                    validation_protocol="stratified_kfold",
                    lifecycle_status="COMPLETED",
                    dataset_descriptor=desc,
                )
            )
            repo.record_plan(
                ExperimentPlanRecord(
                    plan_id=f"plan_hist_{idx}",
                    run_id=rid,
                    model_family="bagging_ensemble",
                    estimator_id="clf_extra_trees",
                    preprocessing_steps=("num_imputer_median", "encoder_onehot"),
                    primary_metric="f1",
                    validation_protocol="stratified_kfold",
                    rationale="Extra trees worked well.",
                )
            )
            repo.record_trial(
                ExperimentTrialRecord(
                    trial_record_id=f"trl_hist_{idx}",
                    run_id=rid,
                    experiment_id=f"exp_hist_{idx}",
                    candidate_id="cand_01",
                    plan_id=f"plan_hist_{idx}",
                    estimator_id="clf_extra_trees",
                    model_family="bagging_ensemble",
                    status="succeeded",
                )
            )
            repo.record_metric(
                ExperimentMetricRecord(
                    metric_id=f"met_hist_{idx}",
                    run_id=rid,
                    trial_id=f"trl_hist_{idx}",
                    experiment_id=f"exp_hist_{idx}",
                    candidate_id="cand_01",
                    dataset_id=desc.dataset_id,
                    dataset_version=desc.dataset_version,
                    metric_name="f1",
                    metric_value=0.89,
                    direction="maximize",
                    evaluation_stage=EvaluationStage.CROSS_VALIDATION,
                    split_identity="split_01",
                    evaluation_protocol="stratified_kfold",
                    estimator_id="clf_extra_trees",
                )
            )

        e3 = ExperienceAwarePlanner(repository=repo)
        bundle = e3.build_planning_bundle(
            run_id="run_cur_e32",
            task_type="binary_classification",
            dataset_profile=profile,
            primary_metric="f1",
            validation_protocol="stratified_kfold",
        )
        assert bundle.memory_mode == "active"
        assert any(h.estimator_id == "clf_extra_trees" for h in bundle.a2_hints)
        assert any(h.hint_kind == "alternative_exploration" for h in bundle.a2_hints)
        assert bundle.a2_advisory_refs

        # A2 retains plan generation ownership and keeps diverse families alongside hinted estimator
        planner = ExperimentPlanner(settings=AgentSettings())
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
                run_id="run_cur_e32",
                request_id=user_req.request_id,
                correlation_id="corr_e32",
                authorized_allowance=3,
                a1_approval_id="appr_e32",
            ),
        )
        est_ids = [p.model.estimator.component_id for p in handoff.valid_plans]
        fams = {p.model.model_family for p in handoff.valid_plans}
        assert "clf_extra_trees" in est_ids
        assert len(fams) >= 2  # Not collapsed to a single historical recipe
        assert handoff.valid_plans[0].provenance.experience_refs == bundle.a2_advisory_refs
    finally:
        repo.close()
