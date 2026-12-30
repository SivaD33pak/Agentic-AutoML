"""Tests for D3.1 — Supported task-type understanding & optional LLM guard (XIV-34)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import PrivacyDecisionReference, PrivacyDecisionStatus
from agentic_automl.data import (
    DataError,
    DatasetManager,
    DatasetProfiler,
    ObjectiveClarificationResult,
    PlanningReadiness,
    SupportedTaskHint,
    TaskAnalyzer,
    TaskErrorCode,
    TaskType,
    build_normalized_request,
)


class _StubClarifier:
    def __init__(
        self, result: ObjectiveClarificationResult | None = None, *, fail: bool = False
    ) -> None:
        self.result = result
        self.fail = fail
        self.called = False

    def clarify_objective(
        self,
        *,
        objective_text: str,
        sanitized_context: Mapping[str, Any],
        privacy_decision: PrivacyDecisionReference,
    ) -> ObjectiveClarificationResult:
        self.called = True
        if self.fail:
            raise RuntimeError("local ollama unavailable")
        assert self.result is not None
        return self.result


@pytest.mark.unit
def test_task_understanding_binary_multiclass_and_regression(
    isolated_workspace: ManagedWorkspace,
    synthetic_classification_csv: Path,
    synthetic_regression_csv: Path,
) -> None:
    manager = DatasetManager(isolated_workspace)
    cls_intake = manager.ingest_local_path(synthetic_classification_csv)
    reg_intake = manager.ingest_local_path(synthetic_regression_csv)
    assert cls_intake.version_record is not None and reg_intake.version_record is not None

    cls_ver = cls_intake.version_record
    cls_req = build_normalized_request(
        request_id="req_cls_01",
        version_record=cls_ver,
        objective_original="Predict customer churn maximizing F1",
        target_column="churn",
        target_confirmed_by_user=True,
    )
    cls_prof = DatasetProfiler().profile_dataset(
        manager,
        dataset_id=cls_ver.dataset_id,
        version_id=cls_ver.version_id,
        target_column="churn",
        task_hint=cls_req.task_hint,
    )
    cls_res = TaskAnalyzer().assess(cls_req, cls_prof)
    assert cls_res.task_interpretation.task_type == TaskType.BINARY_CLASSIFICATION
    assert cls_res.is_planning_ready is True

    reg_ver = reg_intake.version_record
    reg_req = build_normalized_request(
        request_id="req_reg_01",
        version_record=reg_ver,
        objective_original="Predict house price minimizing RMSE",
        target_column="price",
        target_confirmed_by_user=True,
    )
    reg_prof = DatasetProfiler().profile_dataset(
        manager,
        dataset_id=reg_ver.dataset_id,
        version_id=reg_ver.version_id,
        target_column="price",
        task_hint=reg_req.task_hint,
    )
    reg_res = TaskAnalyzer().assess(reg_req, reg_prof)
    assert reg_res.task_interpretation.task_type == TaskType.REGRESSION
    assert reg_res.is_planning_ready is True


@pytest.mark.unit
def test_ambiguous_objective_uses_d4_sanitized_clarifier_and_cannot_bypass_conflict(
    isolated_workspace: ManagedWorkspace,
    synthetic_classification_csv: Path,
) -> None:
    manager = DatasetManager(isolated_workspace)
    intake = manager.ingest_local_path(synthetic_classification_csv)
    assert intake.version_record is not None
    ver = intake.version_record

    # Request was forced via override while objective text itself is vague.
    req = build_normalized_request(
        request_id="req_amb_01",
        version_record=ver,
        objective_original="Analyze this customer table",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    prof = DatasetProfiler().profile_dataset(
        manager,
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        target_column="churn",
    )

    # Clarifier without D4-approved sanitized context must be rejected.
    clarifier = _StubClarifier(
        ObjectiveClarificationResult(
            suggested_task_hint=SupportedTaskHint.CLASSIFICATION,
            clarification_note="Target is binary churn.",
            still_ambiguous=False,
        )
    )
    with pytest.raises(DataError) as exc_priv:
        TaskAnalyzer().assess(req, prof, clarifier=clarifier)
    assert exc_priv.value.error_info.code == TaskErrorCode.PRIVACY_CONTEXT_REQUIRED.value
    assert clarifier.called is False

    # Approved D4 context permits advisory clarifier; failure degrades safely without crashing.
    failing_clarifier = _StubClarifier(fail=True)
    approved_ref = PrivacyDecisionReference(
        decision_id="priv_d3_01",
        status=PrivacyDecisionStatus.REDACTED_APPROVED,
        dataset_version=ver.version_id,
    )
    res_fail = TaskAnalyzer().assess(
        req,
        prof,
        clarifier=failing_clarifier,
        sanitized_context={"target_alias": "TARGET"},
        privacy_decision=approved_ref,
    )
    assert failing_clarifier.called is True
    assert res_fail.task_interpretation.used_llm_assistance is True
    assert res_fail.planning_readiness == PlanningReadiness.READY

    # If LLM claims ambiguity on an unconfirmed objective, task remains BLOCKED.
    unconfirmed_req = req.model_copy(update={"confirmations": ()})
    res_blocked = TaskAnalyzer().assess(
        unconfirmed_req,
        prof,
        clarifier=_StubClarifier(
            ObjectiveClarificationResult(
                suggested_task_hint=SupportedTaskHint.REGRESSION,
                clarification_note="Ambiguous wording",
                still_ambiguous=True,
            )
        ),
        sanitized_context={"target_alias": "TARGET"},
        privacy_decision=approved_ref,
    )
    assert res_blocked.planning_readiness == PlanningReadiness.BLOCKED
    assert res_blocked.task_interpretation.task_type == TaskType.AMBIGUOUS
