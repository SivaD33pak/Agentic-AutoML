"""Tests for E1.2 — Lineage, Config Snapshots & Controlled Artifact References (XIV-118)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agentic_automl.config import ManagedWorkspace, WorkspaceArea
from agentic_automl.contracts import ArtifactKind, ArtifactReference, ChecksumInfo
from agentic_automl.memory import (
    ArtifactAvailabilityState,
    ExperimentArtifactRecord,
    ExperimentConfigRecord,
    ExperimentPlanRecord,
    ExperimentRepository,
    ExperimentRunRecord,
    ExperimentTrialRecord,
    SafeDatasetDescriptor,
)
from agentic_automl.storage import atomic_write_text, sha256_bytes


def _descriptor() -> SafeDatasetDescriptor:
    return SafeDatasetDescriptor(
        dataset_id="ds_e12_001",
        dataset_version="v1",
        fingerprint_sha256="b" * 64,
        row_count=50,
        column_count=4,
        numerical_count=3,
        categorical_count=0,
    )


@pytest.mark.unit
def test_lineage_plan_revisions_configs_and_controlled_artifact_refs(
    isolated_workspace: ManagedWorkspace,
) -> None:
    repo = ExperimentRepository(isolated_workspace)
    try:
        repo.create_run(
            ExperimentRunRecord(
                run_id="run_e12_001",
                correlation_id="corr_e12_001",
                request_id="req_e12_001",
                task_type="regression",
                objective_sanitized="Predict price",
                lifecycle_status="COMPLETED",
                dataset_descriptor=_descriptor(),
            )
        )

        # Plan revision lineage (v1 -> v2)
        p1 = repo.record_plan(
            ExperimentPlanRecord(
                plan_id="plan_e12_v1",
                run_id="run_e12_001",
                plan_version=1,
                model_family="linear",
                estimator_id="reg_ridge",
                preprocessing_steps=("num_imputer_median", "scaler_standard"),
                primary_metric="rmse",
                validation_protocol="kfold",
                generation_source="llm",
                rationale="Baseline regularized linear regression.",
                plan_snapshot={"alpha": 1.0},
            )
        )
        p2 = repo.record_plan(
            ExperimentPlanRecord(
                plan_id="plan_e12_v2",
                run_id="run_e12_001",
                plan_version=2,
                parent_plan_id=p1.plan_id,
                model_family="linear",
                estimator_id="reg_ridge",
                preprocessing_steps=("num_imputer_median", "scaler_robust"),
                primary_metric="rmse",
                validation_protocol="kfold",
                generation_source="corrected",
                rationale="Switch to robust scaler for outlier resistance.",
                plan_snapshot={"alpha": 2.0},
            )
        )

        # Reproducibility snapshot preserves missing seed/versions as None/empty (no fabrication)
        cfg = repo.record_config(
            ExperimentConfigRecord(
                config_id="cfg_e12_001",
                run_id="run_e12_001",
                config_kind="workflow_run_config",
                config_hash="c" * 64,
                random_seed=None,
                environment_versions={"python": "3.13.1"},
                service_versions={"p1": "p1-1.0"},
                budget_snapshot={"max_candidates": 3},
            )
        )
        assert cfg.random_seed is None

        repo.record_trial(
            ExperimentTrialRecord(
                trial_record_id="trl_e12_001",
                run_id="run_e12_001",
                experiment_id="exp_e12_001",
                candidate_id="cand_01",
                plan_id=p2.plan_id,
                config_id=cfg.config_id,
                estimator_id="reg_ridge",
                model_family="linear",
                hyperparameters={"alpha": 2.0},
                preprocessing_steps=("num_imputer_median", "scaler_robust"),
                pipeline_spec_version="1.0",
                pipeline_config_hash="d" * 64,
                status="succeeded",
            )
        )

        # Controlled artifact reference verified on disk vs missing artifact
        content = b'{"report":"ok"}'
        digest = sha256_bytes(content).digest
        write_out = atomic_write_text(
            isolated_workspace,
            "reports/run_e12_001.json",
            content.decode("utf-8"),
            area=WorkspaceArea.ARTIFACTS,
        )
        assert write_out.ok and write_out.logical_target is not None

        f3_ref = ArtifactReference(
            artifact_id="art_e12_ok",
            kind=ArtifactKind.REPORT_JSON,
            logical_name="report.json",
            run_id="run_e12_001",
            checksum=ChecksumInfo(digest=digest),
            logical_locator=write_out.logical_target,
        )
        repo.record_artifact_reference(
            ExperimentArtifactRecord.from_f3_reference(f3_ref, run_id="run_e12_001")
        )
        repo.record_artifact_reference(
            ExperimentArtifactRecord(
                artifact_id="art_e12_missing",
                run_id="run_e12_001",
                kind=ArtifactKind.MODEL_PIPELINE,
                logical_name="missing_model.zip",
                logical_locator="artifacts/missing_model.zip",
                checksum_sha256="e" * 64,
            )
        )

        lineage = repo.get_run_lineage("run_e12_001", verify_artifacts=True)
        assert [p.plan_id for p in lineage.plans] == ["plan_e12_v1", "plan_e12_v2"]
        assert lineage.plans[1].parent_plan_id == "plan_e12_v1"
        assert lineage.trials[0].plan_id == "plan_e12_v2"
        assert lineage.configs[0].random_seed is None
        by_art = {a.artifact_id: a for a in lineage.artifacts}
        assert by_art["art_e12_ok"].availability_state == ArtifactAvailabilityState.AVAILABLE
        assert by_art["art_e12_missing"].availability_state == ArtifactAvailabilityState.UNAVAILABLE
    finally:
        repo.close()


@pytest.mark.unit
def test_e1_rejects_raw_filesystem_paths_secrets_and_alias_maps() -> None:
    with pytest.raises(ValidationError):
        ExperimentArtifactRecord(
            artifact_id="art_bad_path",
            run_id="run_e12_002",
            kind=ArtifactKind.MODEL_PIPELINE,
            logical_name="bad.zip",
            logical_locator=r"C:\Users\secret\model.zip",
        )

    with pytest.raises(ValidationError):
        ExperimentTrialRecord(
            trial_record_id="trl_bad_secret",
            run_id="run_e12_002",
            experiment_id="exp_e12_002",
            candidate_id="cand_01",
            estimator_id="reg_ridge",
            hyperparameters={"api_key": "sk-secret-value"},
            status="succeeded",
        )

    with pytest.raises(ValidationError):
        ExperimentPlanRecord(
            plan_id="plan_bad_alias",
            run_id="run_e12_002",
            model_family="linear",
            estimator_id="reg_ridge",
            primary_metric="rmse",
            validation_protocol="kfold",
            rationale="Testing leak",
            plan_snapshot={"alias_to_original": {"col_0": "email"}},
        )
