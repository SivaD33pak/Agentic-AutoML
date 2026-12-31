"""Tests for E2.4 — Privacy-Safe Retrieval, Final-Test Exclusion & Outage Fallbacks (XIV-124)."""

from __future__ import annotations

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.memory import (
    EvaluationStage,
    ExperienceQuery,
    ExperienceRetriever,
    ExperimentMetricRecord,
    ExperimentRepository,
    ExperimentRunRecord,
    ExperimentTrialRecord,
    MemoryAccessContext,
    MemoryErrorCode,
    MemoryPrivacyScope,
    RetrievalStatus,
    SafeDatasetDescriptor,
)


def _desc(ds_id: str) -> SafeDatasetDescriptor:
    return SafeDatasetDescriptor(
        dataset_id=ds_id,
        dataset_version="v1",
        fingerprint_sha256="5" * 64,
        row_count=150,
        column_count=6,
        numerical_count=5,
        categorical_count=0,
    )


@pytest.mark.unit
def test_e2_excludes_final_test_enforces_privacy_and_handles_outages(
    isolated_workspace: ManagedWorkspace,
) -> None:
    # Unavailable repository returns UNAVAILABLE cleanly without fabrication
    no_repo_res = ExperienceRetriever(None).retrieve(
        ExperienceQuery(task_type="regression", dataset_descriptor=_desc("ds_q"))
    )
    assert no_repo_res.status == RetrievalStatus.UNAVAILABLE
    assert no_repo_res.error is not None
    assert no_repo_res.error.code == MemoryErrorCode.RETRIEVAL_UNAVAILABLE.value
    assert no_repo_res.cases == ()

    repo = ExperimentRepository(isolated_workspace)
    try:
        alice_ctx = MemoryAccessContext(user_id="alice", project_id="p_alice")
        bob_denied = MemoryAccessContext(user_id="bob", project_id="p_bob", allow_shared=False)
        bob_allowed = MemoryAccessContext(
            user_id="bob",
            project_id="p_bob",
            allow_shared=True,
            permitted_shared_projects=("p_alice",),
        )

        # Shared sanitized run with BOTH validation and final_test metrics
        repo.create_run(
            ExperimentRunRecord(
                run_id="run_shared_ft",
                correlation_id="corr_ft",
                request_id="req_ft",
                task_type="regression",
                objective_sanitized="Predict y",
                lifecycle_status="COMPLETED",
                dataset_descriptor=_desc("ds_ft"),
                privacy_scope=MemoryPrivacyScope.SHARED_SANITIZED,
                owner_user_id="alice",
                project_id="p_alice",
                d4_sanitized=True,
                d4_sharing_permitted=True,
            )
        )
        repo.record_trial(
            ExperimentTrialRecord(
                trial_record_id="trl_ft",
                run_id="run_shared_ft",
                experiment_id="exp_ft",
                candidate_id="cand_01",
                estimator_id="reg_ridge",
                status="succeeded",
            )
        )
        repo.record_metric(
            ExperimentMetricRecord(
                metric_id="met_val_ok",
                run_id="run_shared_ft",
                trial_id="trl_ft",
                experiment_id="exp_ft",
                candidate_id="cand_01",
                dataset_id="ds_ft",
                dataset_version="v1",
                metric_name="rmse",
                metric_value=12.5,
                direction="minimize",
                evaluation_stage=EvaluationStage.VALIDATION,
                split_identity="split_dev",
                evaluation_protocol="holdout",
                estimator_id="reg_ridge",
            )
        )
        repo.record_metric(
            ExperimentMetricRecord(
                metric_id="met_final_secret",
                run_id="run_shared_ft",
                trial_id="trl_ft",
                experiment_id="exp_ft",
                candidate_id="cand_01",
                dataset_id="ds_ft",
                dataset_version="v1",
                metric_name="rmse",
                metric_value=9.9,
                direction="minimize",
                evaluation_stage=EvaluationStage.FINAL_TEST,
                split_identity="split_final",
                evaluation_protocol="holdout",
                estimator_id="reg_ridge",
            )
        )

        # Private run for alice that Bob must never see even with allow_shared=True
        repo.create_run(
            ExperimentRunRecord(
                run_id="run_alice_priv_only",
                correlation_id="corr_p",
                request_id="req_p",
                task_type="regression",
                objective_sanitized="Private goal",
                lifecycle_status="COMPLETED",
                dataset_descriptor=_desc("ds_priv"),
                privacy_scope=MemoryPrivacyScope.PRIVATE,
                owner_user_id="alice",
                project_id="p_alice",
            )
        )

        retriever = ExperienceRetriever(repo)

        # Bob without shared permission sees NO_HISTORY
        denied_res = retriever.retrieve(
            ExperienceQuery(
                task_type="regression",
                dataset_descriptor=_desc("ds_bob"),
                access_context=bob_denied,
            )
        )
        assert denied_res.status == RetrievalStatus.NO_HISTORY

        # Bob with permitted shared access sees ONLY run_shared_ft and NEVER final_test 9.9
        allowed_res = retriever.retrieve(
            ExperienceQuery(
                task_type="regression",
                dataset_descriptor=_desc("ds_bob"),
                access_context=bob_allowed,
            )
        )
        assert [c.run_id for c in allowed_res.cases] == ["run_shared_ft"]
        assert allowed_res.final_test_excluded is True
        for case in allowed_res.cases:
            assert all(
                m.evaluation_stage != EvaluationStage.FINAL_TEST
                for m in case.pre_selection_metrics
            )
            assert all(m.metric_value != 9.9 for m in case.pre_selection_metrics)
        for item in allowed_res.knowledge_items:
            assert item.evaluation_stage != EvaluationStage.FINAL_TEST
            assert item.observed_metric_value != 9.9

        # Alice sees both her runs
        alice_res = retriever.retrieve(
            ExperienceQuery(
                task_type="regression",
                dataset_descriptor=_desc("ds_alice"),
                access_context=alice_ctx,
            )
        )
        assert len(alice_res.cases) == 2

        # Closed repository surfaces UNAVAILABLE cleanly
        repo.close()
        outage_res = retriever.retrieve(
            ExperienceQuery(
                task_type="regression",
                dataset_descriptor=_desc("ds_out"),
                access_context=alice_ctx,
            )
        )
        assert outage_res.status == RetrievalStatus.UNAVAILABLE
    finally:
        repo.close()
