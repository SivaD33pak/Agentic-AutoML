"""Tests for D1.4 — Objective capture, target confirmation & F3 request mapping (XIV-27)."""

from __future__ import annotations

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import deserialize_contract_json, serialize_contract_json
from agentic_automl.data import (
    DataError,
    DataErrorCode,
    DatasetManager,
    DecisionSource,
    NormalizedUserRequest,
    ResourcePreferences,
    SupportedTaskHint,
    TargetSuggestion,
    build_normalized_request,
    detect_objective_task_hint,
)


@pytest.mark.unit
def test_build_normalized_request_preserves_verbatim_objective_and_f3_round_trip(
    isolated_workspace: ManagedWorkspace,
    synthetic_classification_csv,
    synthetic_regression_csv,
) -> None:
    manager = DatasetManager(isolated_workspace)
    cls_intake = manager.ingest_local_path(synthetic_classification_csv)
    assert cls_intake.version_record is not None

    verbatim = "  Predict binary customer churn maximizing F1 without modifying wording!  "
    req = build_normalized_request(
        request_id="req_d1_001",
        version_record=cls_intake.version_record,
        objective_original=verbatim,
        target_column="churn",
        target_confirmed_by_user=True,
        metric_preference="f1",
        resource_preferences=ResourcePreferences(
            timeout_seconds=180.0, max_candidates=4, max_trials=12
        ),
    )
    assert req.objective_original == verbatim
    assert req.task_hint == SupportedTaskHint.CLASSIFICATION
    assert req.target_column == "churn"
    assert req.target_confirmation_source == DecisionSource.USER_CONFIRMED
    assert req.dataset_reference.dataset_id == cls_intake.version_record.dataset_id
    assert req.dataset_reference.dataset_version == cls_intake.version_record.version_id

    budget_ref = req.to_budget_reference("budget_d1_001")
    assert budget_ref is not None
    assert budget_ref.max_candidates == 4
    assert budget_ref.max_trials == 12

    round_tripped = deserialize_contract_json(
        NormalizedUserRequest, serialize_contract_json(req)
    )
    assert round_tripped == req

    # Regression objective detection.
    reg_intake = manager.ingest_local_path(synthetic_regression_csv)
    assert reg_intake.version_record is not None
    reg_req = build_normalized_request(
        request_id="req_d1_002",
        version_record=reg_intake.version_record,
        objective_original="Predict continuous house price minimizing RMSE",
        target_column="price",
        target_confirmed_by_user=True,
    )
    assert reg_req.task_hint == SupportedTaskHint.REGRESSION


@pytest.mark.unit
def test_target_confirmation_unsupported_objectives_and_ambiguity_handling(
    isolated_workspace: ManagedWorkspace,
    synthetic_classification_csv,
) -> None:
    manager = DatasetManager(isolated_workspace)
    intake = manager.ingest_local_path(synthetic_classification_csv)
    assert intake.version_record is not None

    # Unsupported targetless / clustering objective is rejected, never silently reinterpreted.
    hint, _ = detect_objective_task_hint("Run k-means clustering to segment customers")
    assert hint == SupportedTaskHint.UNSUPPORTED
    with pytest.raises(DataError) as exc_unsup:
        build_normalized_request(
            request_id="req_unsup",
            version_record=intake.version_record,
            objective_original="Run unsupervised clustering on customer records",
            target_column="churn",
            target_confirmed_by_user=True,
        )
    assert exc_unsup.value.error_info.code == DataErrorCode.UNSUPPORTED_OBJECTIVE.value

    # Unconfirmed target is rejected while surfacing D2/D3 suggestions.
    with pytest.raises(DataError) as exc_target:
        build_normalized_request(
            request_id="req_notarget",
            version_record=intake.version_record,
            objective_original="Predict churn",
            target_column="churn",
            target_confirmed_by_user=False,
            target_suggestions=(
                TargetSuggestion(
                    column_name="churn",
                    source_domain="D2",
                    reason="Binary indicator column at end of table",
                    task_hint=SupportedTaskHint.CLASSIFICATION,
                ),
            ),
        )
    assert exc_target.value.error_info.code == DataErrorCode.TARGET_REQUIRED.value
    assert exc_target.value.error_info.details["suggested_columns"] == ("churn",)

    # Non-existent target column rejected.
    with pytest.raises(DataError) as exc_bad_col:
        build_normalized_request(
            request_id="req_badcol",
            version_record=intake.version_record,
            objective_original="Predict churn",
            target_column="nonexistent_col",
            target_confirmed_by_user=True,
        )
    assert exc_bad_col.value.error_info.code == DataErrorCode.INVALID_TARGET.value

    # Ambiguous objective requires confirmation unless user supplies task_hint_override.
    with pytest.raises(DataError) as exc_ambig:
        build_normalized_request(
            request_id="req_ambig",
            version_record=intake.version_record,
            objective_original="Analyze customer data",
            target_column="churn",
            target_confirmed_by_user=True,
        )
    assert exc_ambig.value.error_info.code == DataErrorCode.CONFIRMATION_REQUIRED.value

    clarified = build_normalized_request(
        request_id="req_ambig",
        version_record=intake.version_record,
        objective_original="Analyze customer data",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    assert clarified.task_hint == SupportedTaskHint.CLASSIFICATION
    assert any(
        c.field_name == "task_hint" and c.source == DecisionSource.EXPLICIT_USER
        for c in clarified.confirmations
    )
