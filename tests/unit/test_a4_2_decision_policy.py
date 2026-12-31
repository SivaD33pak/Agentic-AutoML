"""Tests for A4.2 — Revision Decision Policy & Repeated-Failure Detection (XIV-61)."""

from __future__ import annotations

import pytest

from agentic_automl.agents import (
    FailureClass,
    FailureSignature,
    OutcomeDiagnosis,
    PriorAttemptRecord,
    RevisionDecisionPolicy,
    RevisionDecisionType,
)


def _diag(
    failure_class: FailureClass,
    *,
    eval_valid: bool = False,
    transient: bool = False,
    correctable: bool = True,
    sig_hash: str | None = "a" * 64,
) -> OutcomeDiagnosis:
    sig = (
        FailureSignature(
            signature_hash=sig_hash,
            failure_class=failure_class,
            estimator_id="clf_random_forest",
            key_reason="diag reason",
        )
        if sig_hash is not None
        else None
    )
    return OutcomeDiagnosis(
        run_id="run_a42_001",
        correlation_id="corr_a42_001",
        candidate_id="cand_a42_001",
        plan_id="plan_a42_001",
        failure_class=failure_class,
        evaluation_evidence_valid=eval_valid,
        is_transient_infrastructure=transient,
        is_correctable=correctable,
        failure_signature=sig,
        evidence_refs=("source=M1",),
        summary="Diagnostic summary",
    )


@pytest.mark.unit
def test_four_decisions_and_repeated_failure_escalation() -> None:
    policy = RevisionDecisionPolicy()

    d_ret, _, _, _ = policy.decide(
        _diag(FailureClass.NONE_HEALTHY, eval_valid=True, sig_hash=None)
    )
    assert d_ret == RevisionDecisionType.RETAIN

    d_ref, _, _, _ = policy.decide(
        _diag(FailureClass.OVERFITTING_DETECTED, eval_valid=True, correctable=True)
    )
    assert d_ref == RevisionDecisionType.REFINE

    d_rep, _, _, _ = policy.decide(
        _diag(FailureClass.POOR_PERFORMANCE, eval_valid=True, correctable=True)
    )
    assert d_rep == RevisionDecisionType.REPLACE

    d_trans, _, _, stop_r = policy.decide(
        _diag(FailureClass.TRANSIENT_INFRASTRUCTURE, transient=True, correctable=False)
    )
    assert d_trans == RevisionDecisionType.STOP
    assert stop_r is not None

    # Repeated equivalent failure escalates REFINE -> REPLACE, then REPLACE -> STOP.
    prior_1 = (
        PriorAttemptRecord(
            revision_number=0,
            candidate_id="cand_a42_001",
            plan_id="plan_a42_001",
            estimator_id="clf_random_forest",
            failure_class=FailureClass.TRAINING_FAILURE,
            signature_hash="a" * 64,
            decision=RevisionDecisionType.REFINE,
        ),
    )
    d_esc, _, rep1, _ = policy.decide(
        _diag(FailureClass.TRAINING_FAILURE, correctable=True),
        prior_attempts=prior_1,
        revision_number=1,
    )
    assert rep1 is True
    assert d_esc == RevisionDecisionType.REPLACE

    prior_2 = (
        *prior_1,
        PriorAttemptRecord(
            revision_number=1,
            candidate_id="cand_a42_002",
            plan_id="plan_a42_002",
            estimator_id="clf_random_forest",
            failure_class=FailureClass.TRAINING_FAILURE,
            signature_hash="a" * 64,
            decision=RevisionDecisionType.REPLACE,
        ),
    )
    d_stop, _, rep2, stop_msg = policy.decide(
        _diag(FailureClass.TRAINING_FAILURE, correctable=True),
        prior_attempts=prior_2,
        revision_number=2,
    )
    assert rep2 is True
    assert d_stop == RevisionDecisionType.STOP
    assert stop_msg is not None


@pytest.mark.unit
def test_revision_and_budget_limits_trigger_stop() -> None:
    policy = RevisionDecisionPolicy()
    d_rev_cap, _, _, _ = policy.decide(
        _diag(FailureClass.OVERFITTING_DETECTED, eval_valid=True),
        revision_number=3,
        max_revisions_allowed=2,
    )
    assert d_rev_cap == RevisionDecisionType.STOP

    d_budget_cap, _, _, _ = policy.decide(
        _diag(FailureClass.OVERFITTING_DETECTED, eval_valid=True),
        remaining_budget_seconds=1.0,
    )
    assert d_budget_cap == RevisionDecisionType.STOP
