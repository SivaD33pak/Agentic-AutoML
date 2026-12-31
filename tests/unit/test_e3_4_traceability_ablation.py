"""Tests for E3.4 — Influence Traceability, Safe Fallbacks & Ablation Mode (XIV-128)."""

from __future__ import annotations

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import DatasetManager, DatasetProfiler
from agentic_automl.memory import (
    EvaluationStage,
    ExperienceAwarePlanner,
    ExperimentMetricRecord,
    ExperimentRepository,
    ExperimentRunRecord,
    ExperimentTrialRecord,
    InfluenceDecision,
    MemorySettings,
    SafeDatasetDescriptor,
)


@pytest.mark.unit
def test_influence_traces_ablation_toggle_and_outage_fallbacks(
    isolated_workspace: ManagedWorkspace,
) -> None:
    d1 = DatasetManager(isolated_workspace)
    rows = ["x1,x2,y"] + [f"{i},{i % 3},{i % 2}" for i in range(20)]
    intake = d1.ingest_bytes(
        "\n".join(rows).encode("utf-8"), filename="e34.csv", dataset_name="e34"
    )
    ver = intake.version_record
    assert ver is not None
    profile = DatasetProfiler().profile_dataset(
        d1, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="y"
    )

    # 1. Unavailable retriever -> clean fallback
    unavail_bundle = ExperienceAwarePlanner(retriever=None, repository=None).build_planning_bundle(
        run_id="run_e34_unavail",
        task_type="binary_classification",
        dataset_profile=profile,
    )
    assert unavail_bundle.memory_mode == "fallback_unavailable"
    assert unavail_bundle.preserve_extra_exploration is True
    assert unavail_bundle.influence_traces[0].decision == InfluenceDecision.IGNORED

    repo = ExperimentRepository(isolated_workspace)
    try:
        # 2. Empty history -> clean no-history fallback
        e3 = ExperienceAwarePlanner(repository=repo)
        empty_bundle = e3.build_planning_bundle(
            run_id="run_e34_empty",
            task_type="binary_classification",
            dataset_profile=profile,
        )
        assert empty_bundle.memory_mode == "fallback_no_history"
        assert empty_bundle.preserve_extra_exploration is True

        # Seed prior history
        desc = SafeDatasetDescriptor.from_dataset_profile(profile)
        repo.create_run(
            ExperimentRunRecord(
                run_id="run_prior_e34",
                correlation_id="corr_p",
                request_id="req_p",
                task_type="binary_classification",
                objective_sanitized="Classify y",
                lifecycle_status="COMPLETED",
                dataset_descriptor=desc,
            )
        )
        repo.record_trial(
            ExperimentTrialRecord(
                trial_record_id="trl_p",
                run_id="run_prior_e34",
                experiment_id="exp_p",
                candidate_id="cand_01",
                estimator_id="clf_random_forest",
                status="succeeded",
            )
        )
        repo.record_metric(
            ExperimentMetricRecord(
                metric_id="met_p",
                run_id="run_prior_e34",
                trial_id="trl_p",
                experiment_id="exp_p",
                candidate_id="cand_01",
                dataset_id=desc.dataset_id,
                dataset_version=desc.dataset_version,
                metric_name="f1",
                metric_value=0.88,
                direction="maximize",
                evaluation_stage=EvaluationStage.VALIDATION,
                split_identity="split_01",
                evaluation_protocol="holdout",
                estimator_id="clf_random_forest",
            )
        )

        # 3. Active memory persists auditable influence traces to E1
        repo.create_run(
            ExperimentRunRecord(
                run_id="run_e34_active",
                correlation_id="corr_a",
                request_id="req_a",
                task_type="binary_classification",
                objective_sanitized="Classify y",
                lifecycle_status="PLANNING",
                dataset_descriptor=desc,
            )
        )
        active_bundle = e3.build_planning_bundle(
            run_id="run_e34_active",
            task_type="binary_classification",
            dataset_profile=profile,
        )
        assert active_bundle.memory_mode == "active"
        assert active_bundle.a2_hints
        persisted = e3.persist_influence_traces(active_bundle, plan_id="plan_cur_01")
        assert len(persisted) == len(active_bundle.influence_traces)
        queried = repo.query_influence_traces("run_e34_active")
        assert len(queried) == len(persisted)
        assert all(t.plan_id == "plan_cur_01" for t in queried)

        # 4. Ablation toggle (per-call & via MemorySettings) disables influence cleanly
        ablated_call = e3.build_planning_bundle(
            run_id="run_e34_ablate",
            task_type="binary_classification",
            dataset_profile=profile,
            disable_memory_influence=True,
        )
        assert ablated_call.memory_mode == "ablation_disabled"
        assert ablated_call.ablation_disabled is True
        assert ablated_call.a2_hints == ()
        assert ablated_call.a3_signals == ()
        assert ablated_call.influence_traces[0].ablation_memory_disabled is True

        e3_off = ExperienceAwarePlanner(
            repository=repo,
            settings=MemorySettings(e3_enable_experience_planning=False),
        )
        ablated_cfg = e3_off.build_planning_bundle(
            run_id="run_e34_ablate_cfg",
            task_type="binary_classification",
            dataset_profile=profile,
        )
        assert ablated_cfg.ablation_disabled is True
        assert ablated_cfg.a2_advisory_refs == ()
    finally:
        repo.close()
