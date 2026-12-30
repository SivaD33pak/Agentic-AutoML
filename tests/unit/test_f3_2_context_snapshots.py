"""Tests for F3.2 — Deeply immutable RunContext and snapshot progression (XIV-16)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from agentic_automl.contracts import (
    ArtifactKind,
    ArtifactReference,
    BudgetReference,
    ConfigReference,
    ContextUpdateProposal,
    ContractValidationError,
    DatasetReference,
    PrivacyDecisionReference,
    PrivacyDecisionStatus,
    RunContext,
    RunContextSnapshot,
    derive_next_snapshot,
    verify_snapshot_lineage,
)


def _make_initial_snapshot() -> tuple[RunContextSnapshot, dict[str, object]]:
    caller_summary: dict[str, object] = {
        "metrics": {"best_f1": 0.81},
        "tags": ["tabular", "binary"],
    }
    ctx = RunContext(
        run_id="run_001",
        correlation_id="corr_001",
        request_id="req_001",
        task_id="task_init",
        objective_reference="Predict churn maximizing F1",
        task_type="binary_classification",
        dataset_reference=DatasetReference(
            dataset_id="ds_churn",
            dataset_version="v1",
            fingerprint_sha256="a" * 64,
            row_count=500,
            column_count=12,
        ),
        config_reference=ConfigReference(
            config_version="1.0",
            config_hash="cfg_abc123",
            environment="testing",
        ),
        random_seed=42,
        budget_reference=BudgetReference(
            budget_id="budget_001",
            timeout_seconds=120.0,
            max_candidates=3,
            max_trials=10,
        ),
        privacy_decision=PrivacyDecisionReference(
            decision_id="priv_001",
            status=PrivacyDecisionStatus.REDACTED_APPROVED,
            policy_version="d4-v1",
            dataset_version="v1",
            sanitized_context_ref="sanitized/ds_churn_v1.json",
        ),
        workflow_stage="initialized",
        execution_summary=caller_summary,
    )
    snap = RunContextSnapshot(
        snapshot_id="snap_000",
        sequence_number=0,
        parent_snapshot_id=None,
        context=ctx,
    )
    return snap, caller_summary


def test_run_context_and_snapshot_are_deeply_immutable() -> None:
    snap, caller_summary = _make_initial_snapshot()

    # Mutating caller's input dictionary after construction must not affect the snapshot.
    caller_summary["injected"] = "should_not_appear"
    nested = caller_summary["metrics"]
    assert isinstance(nested, dict)
    nested["best_f1"] = 0.0
    assert "injected" not in snap.context.execution_summary
    assert snap.context.execution_summary["metrics"]["best_f1"] == 0.81

    # Direct top-level or nested mutations must fail.
    with pytest.raises(ValidationError):
        snap.sequence_number = 99  # type: ignore[misc]
    with pytest.raises(ValidationError):
        snap.context.workflow_stage = "mutated"  # type: ignore[misc]
    with pytest.raises(TypeError):
        snap.context.execution_summary["new_key"] = 1  # type: ignore[index]
    with pytest.raises(TypeError):
        snap.context.execution_summary["metrics"]["best_f1"] = 0.1  # type: ignore[index]
    with pytest.raises(TypeError):
        snap.context.contract_versions["f3"] = "9.9"  # type: ignore[index]
    assert isinstance(snap.context.execution_summary["tags"], tuple)
    assert isinstance(snap.context.artifact_references, tuple)


def test_snapshot_progression_via_proposal_preserves_prior_snapshot() -> None:
    snap0, _ = _make_initial_snapshot()
    art1 = ArtifactReference(
        artifact_id="art_spec_01",
        kind=ArtifactKind.PIPELINE_SPEC,
        logical_name="candidate_1_spec",
        run_id="run_001",
        candidate_id="cand_001",
        logical_locator="specs/cand_001.json",
    )
    proposal = ContextUpdateProposal(
        source_snapshot_id="snap_000",
        producer="A2",
        task_id="task_plan",
        active_plan_id="plan_001",
        active_candidate_id="cand_001",
        add_artifact_references=(art1,),
        workflow_stage="planning_complete",
        execution_summary_updates={"candidate_count": 2},
    )

    snap1 = derive_next_snapshot(snap0, next_snapshot_id="snap_001", proposal=proposal)
    assert snap1.sequence_number == 1
    assert snap1.parent_snapshot_id == "snap_000"
    assert snap1.context.run_id == snap0.context.run_id
    assert snap1.context.correlation_id == snap0.context.correlation_id
    assert snap1.context.request_id == snap0.context.request_id
    assert snap1.context.active_plan_id == "plan_001"
    assert snap1.context.workflow_stage == "planning_complete"
    assert snap1.context.execution_summary["candidate_count"] == 2
    assert snap1.context.execution_summary["metrics"]["best_f1"] == 0.81
    assert snap1.context.artifact_references == (art1,)

    # Prior snapshot remains completely unchanged.
    assert snap0.context.active_plan_id is None
    assert snap0.context.workflow_stage == "initialized"
    assert "candidate_count" not in snap0.context.execution_summary
    assert snap0.context.artifact_references == ()

    snap2 = derive_next_snapshot(
        snap1,
        next_snapshot_id="snap_002",
        updates={"active_experiment_id": "exp_001", "workflow_stage": "evaluating"},
        producer="A1",
    )
    verify_snapshot_lineage([snap0, snap1, snap2])


def test_derive_next_snapshot_rejects_stale_or_identity_mutating_updates() -> None:
    snap0, _ = _make_initial_snapshot()
    stale = ContextUpdateProposal(
        source_snapshot_id="snap_other",
        producer="A2",
        workflow_stage="planning",
    )
    with pytest.raises(ContractValidationError, match="does not match current snapshot"):
        derive_next_snapshot(snap0, next_snapshot_id="snap_001", proposal=stale)

    with pytest.raises(ContractValidationError, match="must differ"):
        derive_next_snapshot(snap0, next_snapshot_id="snap_000")

    for forbidden in ("run_id", "correlation_id", "request_id", "created_at"):
        with pytest.raises(ContractValidationError, match="Immutable run identity"):
            derive_next_snapshot(
                snap0,
                next_snapshot_id="snap_001",
                updates={forbidden: "run_999" if forbidden != "created_at" else datetime.now(UTC)},
            )


def test_snapshot_lineage_verification_rejects_broken_chains() -> None:
    snap0, _ = _make_initial_snapshot()
    snap1 = derive_next_snapshot(
        snap0,
        next_snapshot_id="snap_001",
        updates={"workflow_stage": "planned"},
    )
    snap2 = derive_next_snapshot(
        snap1,
        next_snapshot_id="snap_002",
        updates={"workflow_stage": "trained"},
    )

    with pytest.raises(ContractValidationError, match="Non-contiguous"):
        verify_snapshot_lineage([snap0, snap2])

    with pytest.raises(ContractValidationError, match="Initial snapshot"):
        verify_snapshot_lineage([snap1, snap2])


def test_context_rejects_secrets_raw_rows_and_unrestricted_paths() -> None:
    with pytest.raises(ValidationError, match="Sensitive metadata key"):
        RunContext(
            run_id="run_001",
            correlation_id="corr_001",
            execution_summary={"raw_rows": [[1, 2, 3]]},
        )

    with pytest.raises(ValidationError, match="Unrestricted filesystem path"):
        RunContext(
            run_id="run_001",
            correlation_id="corr_001",
            execution_summary={"path": "C:\\Users\\Siva\\secret.csv"},
        )

    with pytest.raises(ValidationError, match="unrestricted filesystem path"):
        DatasetReference(
            dataset_id="ds_01",
            dataset_version="v1",
            profile_reference="/etc/passwd",
        )

    with pytest.raises(ValidationError, match="updated_at must be >= created_at"):
        now = datetime.now(UTC)
        RunContext(
            run_id="run_001",
            correlation_id="corr_001",
            created_at=now,
            updated_at=now - timedelta(seconds=5),
        )
