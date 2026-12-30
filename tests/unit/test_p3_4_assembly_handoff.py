"""Tests for P3.4 — Assembly metadata contract, P4 handoff, and AST isolation (XIV-78)."""

from __future__ import annotations

import ast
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
    AssemblyStatus,
    ColumnGroupSpec,
    EstimatorSpec,
    PipelineAssemblyMetadata,
    PipelineSpecification,
    PipelineTaskType,
    PreprocessingSpec,
    StepSpec,
    build_and_assemble_pipeline,
)


@pytest.mark.unit
def test_assembly_result_f3_roundtrip_and_pipelines_ast_isolation(
    isolated_workspace: ManagedWorkspace,
    synthetic_classification_csv: Path,
) -> None:
    manager = DatasetManager(isolated_workspace)
    ver = manager.ingest_local_path(synthetic_classification_csv).version_record
    assert ver is not None
    profile = DatasetProfiler().profile_dataset(
        manager, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="churn"
    )
    req = build_normalized_request(
        request_id="req_p3_4",
        version_record=ver,
        objective_original="Predict binary churn classification",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, profile)

    spec = PipelineSpecification(
        candidate_id="cand_p3_4",
        run_id="run_p3_4",
        dataset_reference=ver.to_f3_reference(),
        target_column="churn",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        columns=ColumnGroupSpec(
            numerical_columns=("tenure_months", "monthly_spend"),
            categorical_columns=("plan_tier", "region"),
        ),
        preprocessing=PreprocessingSpec(
            enabled=True,
            numerical_steps=(StepSpec(component_id="num_imputer_median"),),
            categorical_steps=(StepSpec(component_id="encoder_onehot"),),
        ),
        estimator=EstimatorSpec(component_id="clf_extra_trees", params={"n_estimators": 20}),
    )
    art = build_and_assemble_pipeline(spec, dataset_profile=profile, task_assessment=task)
    assert art.result.status == AssemblyStatus.SUCCEEDED
    assert art.result.full_config_hash is not None
    assert art.result.preprocessing_config_hash is not None

    roundtripped = deserialize_contract_json(
        PipelineAssemblyMetadata,
        serialize_contract_json(art.result),
        expected_schema_name="p3.pipeline_assembly_result",
    )
    assert roundtripped.full_config_hash == art.result.full_config_hash

    # AST isolation check for src/agentic_automl/pipelines/.
    pkg_dir = Path(__file__).resolve().parents[2] / "src" / "agentic_automl" / "pipelines"
    forbidden = {"llm", "privacy", "sandbox", "optuna", "docker", "streamlit", "sqlite3"}
    for py_file in sorted(pkg_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden
                    assert not alias.name.startswith("agentic_automl.sandbox")
                    assert not alias.name.startswith("agentic_automl.llm")
                    assert not alias.name.startswith("agentic_automl.privacy")
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden
                assert not node.module.startswith("agentic_automl.sandbox")
                assert not node.module.startswith("agentic_automl.llm")
                assert not node.module.startswith("agentic_automl.privacy")
