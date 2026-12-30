"""Tests for D3.5 — Downstream planning guidance, blocking gate & reassessment (XIV-38)."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import deserialize_contract_json, serialize_contract_json
from agentic_automl.data import (
    DataError,
    DatasetManager,
    DatasetProfiler,
    PlanningReadiness,
    SupportedTaskHint,
    TaskAnalyzer,
    TaskErrorCode,
    TaskUnderstandingAssessment,
    build_normalized_request,
    require_planning_ready,
)


@pytest.mark.unit
def test_blocking_gate_reassessment_stale_check_and_f3_roundtrip(
    isolated_workspace: ManagedWorkspace,
    synthetic_classification_csv: Path,
) -> None:
    manager = DatasetManager(isolated_workspace)
    ver = manager.ingest_local_path(synthetic_classification_csv).version_record
    assert ver is not None

    prof = DatasetProfiler().profile_dataset(
        manager,
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        target_column="churn",
    )

    # Blocked when objective cues conflict with request task_hint and lack explicit override.
    bad_req = build_normalized_request(
        request_id="req_block_01",
        version_record=ver,
        objective_original="Predict continuous price RMSE",
        target_column="churn",
        target_confirmed_by_user=True,
    )
    analyzer = TaskAnalyzer()
    blocked = analyzer.assess(bad_req, prof)
    assert blocked.planning_readiness == PlanningReadiness.BLOCKED
    assert blocked.is_planning_ready is False
    assert blocked.planning_guidance is None
    assert blocked.block_reasons

    with pytest.raises(DataError) as exc_blk:
        require_planning_ready(blocked)
    assert exc_blk.value.error_info.code == TaskErrorCode.BLOCKED_ASSESSMENT.value

    # Reassessment with corrected objective releases guidance and links supersedes_assessment_id.
    fixed_req = build_normalized_request(
        request_id="req_fix_01",
        version_record=ver,
        objective_original="Predict customer churn classification",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    ready = analyzer.assess(fixed_req, prof, previous_assessment=blocked)
    assert ready.supersedes_assessment_id == blocked.assessment_id
    assert ready.is_planning_ready is True
    guidance = require_planning_ready(ready, expected_dataset_reference=ver.to_f3_reference())
    assert guidance.confirmed_target_column == "churn"

    # Stale dataset version reference is rejected.
    stale_ref = ver.to_f3_reference().model_copy(update={"dataset_version": "v99"})
    with pytest.raises(DataError) as exc_stale:
        require_planning_ready(ready, expected_dataset_reference=stale_ref)
    assert exc_stale.value.error_info.code == TaskErrorCode.STALE_ASSESSMENT.value

    # F3 JSON contract round-trip.
    roundtripped = deserialize_contract_json(
        TaskUnderstandingAssessment,
        serialize_contract_json(ready),
        expected_schema_name="d3.task_understanding",
    )
    assert roundtripped.assessment_id == ready.assessment_id
