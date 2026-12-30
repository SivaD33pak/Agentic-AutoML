"""Tests for P2.4 — Construction result contract, provenance, and disabled mode (XIV-73)."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import deserialize_contract_json, serialize_contract_json
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.pipelines import (
    ColumnGroupSpec,
    ConstructionStatus,
    EstimatorSpec,
    PipelineSpecification,
    PipelineTaskType,
    PreprocessingConstructionResult,
    PreprocessingSpec,
    build_preprocessor,
)


@pytest.mark.unit
def test_preprocessing_result_contract_roundtrip_and_numeric_disabled_mode(
    isolated_workspace: ManagedWorkspace,
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "all_numeric.csv"
    lines = ["f1,f2,target"]
    for idx in range(15):
        lines.append(f"{idx + 1},{idx * 2.5},{1 if idx % 2 == 0 else 0}")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    manager = DatasetManager(isolated_workspace)
    ver = manager.ingest_local_path(csv_path).version_record
    assert ver is not None
    profile = DatasetProfiler().profile_dataset(
        manager, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="target"
    )
    req = build_normalized_request(
        request_id="req_p2_4",
        version_record=ver,
        objective_original="Predict target binary classification",
        target_column="target",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, profile)

    spec = PipelineSpecification(
        candidate_id="cand_noprep",
        dataset_reference=ver.to_f3_reference(),
        target_column="target",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        columns=ColumnGroupSpec(numerical_columns=("f1", "f2")),
        preprocessing=PreprocessingSpec(enabled=False),
        estimator=EstimatorSpec(component_id="clf_random_forest"),
    )
    art = build_preprocessor(spec, dataset_profile=profile, task_assessment=task)
    assert art.result.status == ConstructionStatus.SUCCEEDED
    assert art.result.preprocessing_enabled is False
    assert art.preprocessor is None
    assert art.result.preprocessing_config_hash is not None

    roundtripped = deserialize_contract_json(
        PreprocessingConstructionResult,
        serialize_contract_json(art.result),
        expected_schema_name="p2.preprocessing_result",
    )
    assert roundtripped.preprocessing_config_hash == art.result.preprocessing_config_hash
