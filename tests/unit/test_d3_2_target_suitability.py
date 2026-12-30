"""Tests for D3.2 — Target suitability assessment and blocking (XIV-35)."""

from __future__ import annotations

import pandas as pd
import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import (
    AccuracyLabel,
    AccuracyResultMetadata,
    D3TaskSettings,
    DatasetManager,
    DatasetProfiler,
    PlanningReadiness,
    SupportedTaskHint,
    TargetSuitabilityStatus,
    TaskAnalyzer,
    build_normalized_request,
)


@pytest.mark.unit
def test_target_suitability_blocks_constant_non_numeric_and_mismatch(
    isolated_workspace: ManagedWorkspace,
) -> None:
    manager = DatasetManager(isolated_workspace)
    # 1. Constant target -> UNSUITABLE (blocked)
    const_csv = b"f1,y\n" + b"\n".join(f"{i},1".encode() for i in range(15))
    c_ver = manager.ingest_bytes(const_csv, filename="const.csv").version_record
    assert c_ver is not None
    c_req = build_normalized_request(
        request_id="req_const",
        version_record=c_ver,
        objective_original="Classify y",
        target_column="y",
        target_confirmed_by_user=True,
    )
    c_prof = DatasetProfiler().profile_dataset(
        manager, dataset_id=c_ver.dataset_id, version_id=c_ver.version_id, target_column="y"
    )
    c_res = TaskAnalyzer().assess(c_req, c_prof)
    assert c_res.target_suitability.status == TargetSuitabilityStatus.UNSUITABLE
    assert c_res.planning_readiness == PlanningReadiness.BLOCKED
    assert c_res.planning_guidance is None

    # 2. Non-numeric target for regression -> UNSUITABLE (blocked)
    str_csv = b"f1,label\n" + b"\n".join(f"{i},cat_{i % 3}".encode() for i in range(15))
    s_ver = manager.ingest_bytes(str_csv, filename="str_reg.csv").version_record
    assert s_ver is not None
    s_req = build_normalized_request(
        request_id="req_sreg",
        version_record=s_ver,
        objective_original="Predict continuous regression target",
        target_column="label",
        target_confirmed_by_user=True,
    )
    s_prof = DatasetProfiler().profile_dataset(
        manager,
        dataset_id=s_ver.dataset_id,
        version_id=s_ver.version_id,
        target_column="label",
        task_hint=SupportedTaskHint.REGRESSION,
    )
    s_res = TaskAnalyzer().assess(s_req, s_prof)
    assert s_res.target_suitability.status == TargetSuitabilityStatus.UNSUITABLE
    assert s_res.planning_readiness == PlanningReadiness.BLOCKED

    # 3. Binary 0/1 target with regression request -> REQUIRES_CLARIFICATION (blocked)
    bin_csv = b"f1,flag\n" + b"\n".join(f"{i},{i % 2}".encode() for i in range(15))
    b_ver = manager.ingest_bytes(bin_csv, filename="bin_reg.csv").version_record
    assert b_ver is not None
    b_req = build_normalized_request(
        request_id="req_breg",
        version_record=b_ver,
        objective_original="Predict numeric score minimizing RMSE",
        target_column="flag",
        target_confirmed_by_user=True,
    )
    b_prof = DatasetProfiler().profile_dataset(
        manager,
        dataset_id=b_ver.dataset_id,
        version_id=b_ver.version_id,
        target_column="flag",
        task_hint=SupportedTaskHint.REGRESSION,
    )
    b_res = TaskAnalyzer().assess(b_req, b_prof)
    assert b_res.target_suitability.status == TargetSuitabilityStatus.REQUIRES_CLARIFICATION
    assert b_res.planning_readiness == PlanningReadiness.BLOCKED


@pytest.mark.unit
def test_target_suitability_warnings_vs_incomplete_target_profile(
    isolated_workspace: ManagedWorkspace,
) -> None:
    manager = DatasetManager(isolated_workspace)
    rows = [f"{i},{1 if i >= 17 else 0}" for i in range(20)]
    csv_bytes = ("f1,churn\n" + "\n".join(rows) + "\n").encode()
    ver = manager.ingest_bytes(csv_bytes, filename="imb.csv").version_record
    assert ver is not None
    req = build_normalized_request(
        request_id="req_imb",
        version_record=ver,
        objective_original="Predict churn classification",
        target_column="churn",
        target_confirmed_by_user=True,
    )
    prof = DatasetProfiler().profile_dataset(
        manager,
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        target_column="churn",
        task_hint=SupportedTaskHint.CLASSIFICATION,
    )
    res_warn = TaskAnalyzer().assess(req, prof)
    assert res_warn.target_suitability.status == TargetSuitabilityStatus.SUITABLE_WITH_WARNINGS
    assert res_warn.planning_readiness == PlanningReadiness.READY_WITH_WARNINGS
    assert res_warn.planning_guidance is not None

    # Incomplete target profile must block downstream planning per D3 Section 15.
    incomplete_prof = prof.model_copy(
        update={
            "target_accuracy": AccuracyResultMetadata(
                label=AccuracyLabel.INCOMPLETE,
                method="interrupted",
                reason="Simulated target profile interruption",
            ),
            "target_profile": None,
        }
    )
    res_inc = TaskAnalyzer(D3TaskSettings()).assess(req, incomplete_prof)
    assert res_inc.target_suitability.status == TargetSuitabilityStatus.UNSUITABLE
    assert res_inc.planning_readiness == PlanningReadiness.BLOCKED
    assert pd.DataFrame({"a": [1]}).shape == (1, 1)
