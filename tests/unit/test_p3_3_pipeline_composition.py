"""Tests for P3.3 — Complete unfitted sklearn Pipeline and passthrough composition (XIV-77)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from agentic_automl.config import ManagedWorkspace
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
    PipelineErrorCode,
    PipelineSpecification,
    PipelineTaskType,
    PreprocessingArtifact,
    PreprocessingSpec,
    StepSpec,
    assemble_model_pipeline,
    build_and_assemble_pipeline,
    build_preprocessor,
)


@pytest.mark.unit
def test_compose_unfitted_pipeline_and_passthrough_mode_and_reject_fitted_prep(
    isolated_workspace: ManagedWorkspace,
    synthetic_regression_csv: Path,
    tmp_path: Path,
) -> None:
    manager = DatasetManager(isolated_workspace)
    ver = manager.ingest_local_path(synthetic_regression_csv).version_record
    assert ver is not None
    profile = DatasetProfiler().profile_dataset(
        manager, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="price"
    )
    req = build_normalized_request(
        request_id="req_p3_3",
        version_record=ver,
        objective_original="Predict continuous house price",
        target_column="price",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.REGRESSION,
    )
    task = TaskAnalyzer().assess(req, profile)

    spec = PipelineSpecification(
        candidate_id="cand_p3_3",
        dataset_reference=ver.to_f3_reference(),
        target_column="price",
        task_type=PipelineTaskType.REGRESSION,
        columns=ColumnGroupSpec(
            numerical_columns=("area_sqm", "rooms", "building_age"),
            categorical_columns=("material",),
        ),
        preprocessing=PreprocessingSpec(
            enabled=True,
            numerical_steps=(StepSpec(component_id="num_imputer_mean"),),
            categorical_steps=(StepSpec(component_id="encoder_onehot"),),
        ),
        estimator=EstimatorSpec(component_id="reg_random_forest", params={"n_estimators": 15}),
    )
    assembled = build_and_assemble_pipeline(spec, dataset_profile=profile, task_assessment=task)
    assert assembled.result.status == AssemblyStatus.SUCCEEDED
    assert isinstance(assembled.pipeline, Pipeline)
    assert [n for n, _ in assembled.pipeline.steps] == ["preprocessor", "estimator"]
    assert assembled.result.passthrough_used is False
    assert not hasattr(assembled.pipeline.named_steps["estimator"], "estimators_")

    # Reject pre-fitted preprocessing passed into assemble_model_pipeline.
    prep = build_preprocessor(spec, dataset_profile=profile, task_assessment=task)
    assert prep.preprocessor is not None
    df = pd.read_csv(synthetic_regression_csv)
    prep.preprocessor.fit(df.drop(columns=["price"]), df["price"])
    fitted_res = assemble_model_pipeline(
        spec,
        preprocessing=PreprocessingArtifact(preprocessor=prep.preprocessor, result=prep.result),
        dataset_profile=profile,
        task_assessment=task,
    )
    assert fitted_res.result.status == AssemblyStatus.FAILED
    assert any(
        e.code == PipelineErrorCode.FITTED_STATE_DETECTED.value for e in fitted_res.result.errors
    )

    # Passthrough mode on numeric-only dataset when preprocessing.enabled=False.
    num_csv = tmp_path / "num_only_reg.csv"
    num_lines = ["x1,x2,y"] + [f"{i},{i * 1.5},{i * 3.0}" for i in range(15)]
    num_csv.write_text("\n".join(num_lines) + "\n", encoding="utf-8")
    ver_num = manager.ingest_local_path(num_csv).version_record
    assert ver_num is not None
    prof_num = DatasetProfiler().profile_dataset(
        manager, dataset_id=ver_num.dataset_id, version_id=ver_num.version_id, target_column="y"
    )
    req_num = build_normalized_request(
        request_id="req_p3_3_pass",
        version_record=ver_num,
        objective_original="Predict continuous target y RMSE",
        target_column="y",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.REGRESSION,
    )
    task_num = TaskAnalyzer().assess(req_num, prof_num)
    pass_spec = PipelineSpecification(
        candidate_id="cand_pass",
        dataset_reference=ver_num.to_f3_reference(),
        target_column="y",
        task_type=PipelineTaskType.REGRESSION,
        columns=ColumnGroupSpec(numerical_columns=("x1", "x2")),
        preprocessing=PreprocessingSpec(enabled=False),
        estimator=EstimatorSpec(component_id="reg_linear_regression"),
    )
    pass_art = build_and_assemble_pipeline(
        pass_spec, dataset_profile=prof_num, task_assessment=task_num
    )
    assert pass_art.result.status == AssemblyStatus.SUCCEEDED
    assert pass_art.result.passthrough_used is True
    assert pass_art.pipeline is not None
    assert pass_art.pipeline.named_steps["preprocessor"] == "passthrough"
