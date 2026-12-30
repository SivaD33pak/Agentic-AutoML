"""Tests for F3.5 — Consumer integration, composition, and boundary audit (XIV-19)."""

from __future__ import annotations

import ast
import hashlib
import io
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field

from agentic_automl.config import bootstrap_application
from agentic_automl.contracts import (
    ArtifactId,
    ArtifactKind,
    ArtifactReference,
    BudgetReference,
    CandidateId,
    ChecksumInfo,
    ConfigReference,
    ContextUpdateProposal,
    ContractMetadata,
    ContractValidationError,
    CorrelationId,
    DatasetReference,
    ErrorCategory,
    ErrorInfo,
    EventCategory,
    ExperimentId,
    PlanId,
    PrivacyDecisionReference,
    PrivacyDecisionStatus,
    RequestId,
    RunContext,
    RunContextSnapshot,
    RunEvent,
    RunId,
    SafeMetadataMap,
    UnsupportedContractVersionError,
    derive_next_snapshot,
    deserialize_contract_json,
    empty_safe_mapping,
    serialize_contract_json,
    verify_snapshot_lineage,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACTS_DIR = REPO_ROOT / "src" / "agentic_automl" / "contracts"


# Representative domain-owned models composing F3 contracts without broad inheritance.
class _F2InferenceRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata
    request_id: RequestId
    run_id: RunId
    correlation_id: CorrelationId
    budget: BudgetReference
    privacy_decision: PrivacyDecisionReference
    prompt_summary: str


class _A2ExperimentPlan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata
    plan_id: PlanId
    run_id: RunId
    candidate_ids: tuple[CandidateId, ...]
    strategy_notes: str


class _P1PipelineSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata
    candidate_id: CandidateId
    estimator_name: str
    steps: tuple[str, ...]


class _P4ValidationResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata
    candidate_id: CandidateId
    passed: bool
    error: ErrorInfo | None = None


class _M1TrainingResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata
    run_id: RunId
    candidate_id: CandidateId
    metrics: SafeMetadataMap = Field(default_factory=empty_safe_mapping)


class _E1ExperimentRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata
    experiment_id: ExperimentId
    run_id: RunId
    plan_id: PlanId
    candidate_id: CandidateId
    artifact_refs: tuple[ArtifactReference, ...]
    events: tuple[RunEvent, ...]


class _S3ArtifactManifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: ContractMetadata
    artifact_id: ArtifactId
    reference: ArtifactReference
    package_format: str


def test_f1_bootstrap_and_logging_integrate_cleanly_with_f3_contracts(tmp_path: Path) -> None:
    log_buffer = io.StringIO()
    app_ctx = bootstrap_application(
        environment="testing",
        app_overrides={"workspace_root": tmp_path / "ws", "log_format": "json"},
        log_stream=log_buffer,
        logger_name="agentic_automl.f3_integration",
    )
    snapshot_bytes = json.dumps(app_ctx.config.safe_snapshot(), sort_keys=True).encode("utf-8")
    cfg_hash = hashlib.sha256(snapshot_bytes).hexdigest()

    run_ctx = RunContext(
        run_id="run_f1_f3",
        correlation_id="corr_f1_f3",
        config_reference=ConfigReference(
            config_version="1.0",
            config_hash=cfg_hash,
            environment=app_ctx.environment.value,
        ),
        random_seed=app_ctx.config.app.random_seed,
    )
    app_ctx.logger.info(
        "Initialized RunContext",
        extra={"run_id": run_ctx.run_id, "correlation_id": run_ctx.correlation_id},
    )

    lines = [json.loads(line) for line in log_buffer.getvalue().strip().splitlines()]
    assert lines[-1]["run_id"] == "run_f1_f3"
    assert lines[-1]["correlation_id"] == "corr_f1_f3"


def test_representative_multi_domain_workflow_composition_and_round_trip() -> None:
    now = datetime.now(UTC)
    snap0 = RunContextSnapshot(
        snapshot_id="snap_000",
        sequence_number=0,
        context=RunContext(
            run_id="run_e2e_01",
            correlation_id="corr_e2e_01",
            request_id="req_e2e_01",
            task_id="task_intake",
            dataset_reference=DatasetReference(
                dataset_id="ds_iris",
                dataset_version="v1",
                row_count=150,
                column_count=5,
            ),
            budget_reference=BudgetReference(
                budget_id="budget_01",
                deadline_at=now + timedelta(minutes=5),
                timeout_seconds=300.0,
                max_candidates=2,
                max_trials=5,
            ),
            privacy_decision=PrivacyDecisionReference(
                decision_id="priv_01",
                status=PrivacyDecisionStatus.APPROVED,
                policy_version="d4-1.0",
                dataset_version="v1",
                decided_at=now,
                sanitized_context_ref="sanitized/ds_iris_v1.json",
            ),
            random_seed=42,
            workflow_stage="intake_complete",
        ),
    )

    # F2 consumes F3 request/correlation/budget/privacy references.
    f2_req = _F2InferenceRequest(
        metadata=ContractMetadata(
            schema_name="f2.inference_request",
            producer="A2",
            run_id=snap0.context.run_id,
            correlation_id=snap0.context.correlation_id,
            request_id=snap0.context.request_id,
        ),
        request_id="req_e2e_01",
        run_id=snap0.context.run_id,
        correlation_id=snap0.context.correlation_id,
        budget=snap0.context.budget_reference,  # type: ignore[arg-type]
        privacy_decision=snap0.context.privacy_decision,  # type: ignore[arg-type]
        prompt_summary="Propose 2 tabular classification candidates",
    )
    assert deserialize_contract_json(
        _F2InferenceRequest, serialize_contract_json(f2_req)
    ) == f2_req

    # A2 & P1 compose F3 metadata and IDs without inheritance.
    plan = _A2ExperimentPlan(
        metadata=ContractMetadata(schema_name="a2.plan", producer="A2", run_id="run_e2e_01"),
        plan_id="plan_001",
        run_id="run_e2e_01",
        candidate_ids=("cand_001",),
        strategy_notes="Baseline linear + tree candidates",
    )
    spec = _P1PipelineSpec(
        metadata=ContractMetadata(schema_name="p1.spec", producer="P1", run_id="run_e2e_01"),
        candidate_id=plan.candidate_ids[0],
        estimator_name="RandomForestClassifier",
        steps=("impute", "encode", "classify"),
    )
    p4_ok = _P4ValidationResult(
        metadata=ContractMetadata(schema_name="p4.validation", producer="P4", run_id="run_e2e_01"),
        candidate_id=spec.candidate_id,
        passed=True,
    )
    assert p4_ok.passed is True

    # M1 trains and S3 registers an artifact referenced via ArtifactReference.
    m1_res = _M1TrainingResult(
        metadata=ContractMetadata(schema_name="m1.result", producer="M1", run_id="run_e2e_01"),
        run_id="run_e2e_01",
        candidate_id="cand_001",
        metrics={"cv_f1": 0.94},
    )
    art_ref = ArtifactReference(
        artifact_id="art_model_01",
        kind=ArtifactKind.MODEL_PIPELINE,
        logical_name="rf_pipeline_v1",
        run_id="run_e2e_01",
        experiment_id="exp_001",
        candidate_id="cand_001",
        checksum=ChecksumInfo(digest="b" * 64),
        logical_locator="models/exp_001/model.zip",
    )
    manifest = _S3ArtifactManifest(
        metadata=ContractMetadata(schema_name="s3.manifest", producer="S3", run_id="run_e2e_01"),
        artifact_id=art_ref.artifact_id,
        reference=art_ref,
        package_format="zip+json",
    )
    assert manifest.reference.artifact_id == "art_model_01"

    # A1 derives next snapshot from typed ContextUpdateProposal.
    snap1 = derive_next_snapshot(
        snap0,
        next_snapshot_id="snap_001",
        proposal=ContextUpdateProposal(
            source_snapshot_id=snap0.snapshot_id,
            producer="M1",
            task_id="task_train",
            active_plan_id=plan.plan_id,
            active_candidate_id="cand_001",
            active_experiment_id="exp_001",
            add_artifact_references=(art_ref,),
            workflow_stage="training_complete",
            execution_summary_updates=dict(m1_res.metrics),
        ),
    )
    verify_snapshot_lineage([snap0, snap1])

    event = RunEvent(
        event_type="experiment.completed",
        category=EventCategory.EXPERIMENT,
        producer="A1",
        run_id=snap1.context.run_id,
        correlation_id=snap1.context.correlation_id,
        snapshot_id=snap1.snapshot_id,
        plan_id=plan.plan_id,
        candidate_id="cand_001",
        experiment_id="exp_001",
        artifact_id=art_ref.artifact_id,
        payload={"cv_f1": 0.94},
    )
    e1_record = _E1ExperimentRecord(
        metadata=ContractMetadata(schema_name="e1.record", producer="E1", run_id="run_e2e_01"),
        experiment_id="exp_001",
        run_id="run_e2e_01",
        plan_id=plan.plan_id,
        candidate_id="cand_001",
        artifact_refs=(art_ref,),
        events=(event,),
    )
    round_tripped = deserialize_contract_json(
        _E1ExperimentRecord, serialize_contract_json(e1_record)
    )
    assert round_tripped == e1_record


def test_consumer_rejects_unsupported_contract_version_explicitly() -> None:
    payload: dict[str, Any] = {
        "metadata": {"schema_name": "p1.spec", "schema_version": "2.0"},
        "candidate_id": "cand_001",
        "estimator_name": "LogisticRegression",
        "steps": ["scale", "classify"],
    }
    with pytest.raises(UnsupportedContractVersionError):
        deserialize_contract_json(_P1PipelineSpec, json.dumps(payload))

    bad_payload: dict[str, Any] = {
        "metadata": {"schema_name": "p1.spec", "schema_version": "1.0"},
        "candidate_id": "bad/id",
        "estimator_name": "LogisticRegression",
        "steps": ["scale", "classify"],
    }
    with pytest.raises(ContractValidationError):
        deserialize_contract_json(_P1PipelineSpec, json.dumps(bad_payload))


def test_contracts_package_has_no_forbidden_imports_or_f4_package() -> None:
    forbidden_roots = {
        "ollama",
        "sqlite3",
        "docker",
        "streamlit",
        "sklearn",
        "pandas",
        "numpy",
        "optuna",
        "shap",
        "httpx",
        "requests",
        "fastapi",
    }

    py_files = sorted(CONTRACTS_DIR.glob("*.py"))
    assert len(py_files) >= 6

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    assert root not in forbidden_roots, (
                        f"Forbidden import {alias.name} in {py_file}"
                    )
                    assert not alias.name.startswith("agentic_automl.config"), (
                        f"contracts must not import config ({alias.name})"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".", 1)[0]
                assert root not in forbidden_roots, f"Forbidden import {node.module} in {py_file}"
                if node.module.startswith("agentic_automl."):
                    assert node.module.startswith("agentic_automl.contracts"), (
                        f"contracts must not import sibling domain package: {node.module}"
                    )

    # Confirm no separate F4 package was created.
    src_pkg = REPO_ROOT / "src" / "agentic_automl"
    assert not (src_pkg / "f4").exists()
    assert not (src_pkg / "context").exists()
    assert ErrorCategory.CONTRACT.value == "contract"
