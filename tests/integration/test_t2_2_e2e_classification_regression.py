"""T2.2 — End-to-End Classification & Regression Scenarios (XIV-154)."""

from __future__ import annotations

import csv
import io
import json
import threading
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from agentic_automl.agents import AgentSettings, AutoMLOrchestrator, RunState
from agentic_automl.artifacts import ArtifactManager
from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.llm import (
    LLMProvider,
    LLMSettings,
    ModelAvailability,
    ReadinessReport,
    ResponseFormatMode,
    RuntimeStatus,
)
from agentic_automl.llm.provider import ProviderCallOutput
from agentic_automl.memory import ExperimentRepository
from agentic_automl.privacy import PrivacyController
from agentic_automl.sandbox import (
    EffectiveResourceLimits,
    RawContainerRun,
    SandboxManager,
    SandboxSettings,
)
from agentic_automl.sandbox.worker_entry import main as worker_main
from agentic_automl.training import SplitConfig, TrainingController


class _InProcessOptionAAdapter:
    def check_image_available(self, image: str) -> tuple[bool, str | None]:
        return True, None

    def cleanup_container(self, container_name: str) -> tuple[bool, str | None]:
        return True, None

    def run_container(
        self,
        *,
        container_name: str,
        request,
        input_host_dir: Path,
        output_host_dir: Path,
        dataset_host_file: Path | None,
        cancel_event: threading.Event | None,
    ) -> RawContainerRun:
        argv = [
            "--spec",
            str(input_host_dir / "spec.json"),
            "--profile",
            str(input_host_dir / "profile.json"),
            "--task",
            str(input_host_dir / "task.json"),
            "--output",
            str(output_host_dir / "worker_result.json"),
            "--mode",
            request.policy.worker_mode,
        ]
        if request.job_config is not None:
            argv.extend(["--job-config", str(input_host_dir / "job_config.json")])
        if dataset_host_file is not None:
            argv.extend(["--dataset", str(dataset_host_file)])
        rc = worker_main(argv)
        return RawContainerRun(
            exit_code=rc,
            stdout="option_a_ok",
            stderr="",
            duration_seconds=0.02,
            effective_limits=EffectiveResourceLimits(
                cpu_limit=1.0,
                memory_mb=1024,
                disk_mb=256,
                pids_limit=64,
                timeout_seconds=120.0,
                network_disabled=True,
                user="10001:10001",
                read_only_root_fs=True,
                capabilities_dropped=True,
                no_new_privileges=True,
                verified_by_runtime=True,
            ),
        )


class _TaskMockLLM(LLMProvider):
    def __init__(self, *, task_kind: str) -> None:
        super().__init__(LLMSettings())
        self._task_kind = task_kind
        self.prompts: list[str] = []

    def _probe_runtime_and_model(self, timeout_seconds: float) -> ReadinessReport:
        return ReadinessReport(
            provider="ollama",
            endpoint=self._settings.endpoint,
            configured_model=self._settings.model_name,
            runtime_status=RuntimeStatus.AVAILABLE,
            model_availability=ModelAvailability.AVAILABLE,
        )

    def _execute_provider_call(
        self,
        *,
        request,
        effective_generation,
        response_mode: ResponseFormatMode,
        timeout_seconds: float,
    ) -> ProviderCallOutput:
        self.prompts.append("\n".join(m.content for m in request.messages))
        if self._task_kind == "regression":
            payload = {
                "strategies": [
                    {
                        "model_family": "linear",
                        "estimator_id": "reg_ridge",
                        "numerical_step_ids": ["num_imputer_median", "scaler_standard"],
                        "categorical_step_ids": ["cat_imputer_most_frequent", "encoder_onehot"],
                        "tuning_intensity": "none",
                        "suggested_max_trials": 1,
                        "primary_metric": "rmse",
                        "rationale": "Ridge regression on mixed tabular features",
                    },
                    {
                        "model_family": "bagging_ensemble",
                        "estimator_id": "reg_random_forest",
                        "estimator_params": {"n_estimators": 20},
                        "numerical_step_ids": ["num_imputer_median"],
                        "categorical_step_ids": ["cat_imputer_most_frequent", "encoder_onehot"],
                        "tuning_intensity": "none",
                        "suggested_max_trials": 1,
                        "primary_metric": "rmse",
                        "rationale": "Random forest regressor",
                    },
                ]
            }
        else:
            metric = "f1_macro" if self._task_kind == "multiclass" else "f1"
            payload = {
                "strategies": [
                    {
                        "model_family": "linear",
                        "estimator_id": "clf_logistic_regression",
                        "estimator_params": {"max_iter": 500},
                        "numerical_step_ids": ["num_imputer_median", "scaler_standard"],
                        "categorical_step_ids": ["cat_imputer_most_frequent", "encoder_onehot"],
                        "tuning_intensity": "none",
                        "suggested_max_trials": 1,
                        "primary_metric": metric,
                        "rationale": "Linear classifier with imputation and scaling",
                    },
                    {
                        "model_family": "bagging_ensemble",
                        "estimator_id": "clf_random_forest",
                        "estimator_params": {"n_estimators": 25},
                        "numerical_step_ids": ["num_imputer_median"],
                        "categorical_step_ids": ["cat_imputer_most_frequent", "encoder_onehot"],
                        "tuning_intensity": "none",
                        "suggested_max_trials": 1,
                        "primary_metric": metric,
                        "rationale": "Random forest classifier",
                    },
                ]
            }
        return ProviderCallOutput(
            text_content=json.dumps(payload),
            done=True,
            done_reason="stop",
            model_name=self._settings.model_name,
            model_digest="sha256:mock",
            runtime_version="0.40",
            prompt_tokens=110,
            completion_tokens=70,
            response_mode_used=response_mode,
        )


def _run_e2e_scenario(
    workspace: ManagedWorkspace,
    csv_path: Path,
    *,
    run_id: str,
    target: str,
    objective: str,
    task_hint: SupportedTaskHint,
    task_kind: str,
    sample_row: dict[str, object],
) -> None:
    dm = DatasetManager(workspace)
    intake = dm.ingest_local_path(csv_path)
    assert intake.version_record is not None
    ver = intake.version_record
    profile = DatasetProfiler().profile_dataset(
        dm, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column=target
    )
    req = build_normalized_request(
        request_id=f"req_{run_id}",
        version_record=ver,
        objective_original=objective,
        target_column=target,
        target_confirmed_by_user=True,
        task_hint_override=task_hint,
    )
    task = TaskAnalyzer().assess(req, profile)
    priv = PrivacyController(workspace, dm)
    priv_assessment = priv.assess_and_sanitize(
        dataset_id=ver.dataset_id, version_id=ver.version_id, profile=profile
    )

    sbx = SandboxManager(
        workspace, settings=SandboxSettings(), adapter=_InProcessOptionAAdapter()
    )
    tc = TrainingController(sbx)
    repo = ExperimentRepository(workspace)
    art_mgr = ArtifactManager(workspace)
    mock_llm = _TaskMockLLM(task_kind=task_kind)
    try:
        orch = AutoMLOrchestrator(
            workspace=workspace,
            settings=AgentSettings(a1_max_candidates=2, a1_max_total_experiments=6),
            llm_provider=mock_llm,
            privacy_controller=priv,
            training_controller=tc,
            experiment_repository=repo,
            artifact_manager=art_mgr,
        )
        rec = orch.run_workflow(
            run_id=run_id,
            correlation_id=f"corr_{run_id}",
            user_request=req,
            dataset_profile=profile,
            task_assessment=task,
            privacy_assessment=priv_assessment,
            dataset_relative_path=ver.storage_locator,
            dataset_manager=dm,
            split_config=SplitConfig(n_splits=3),
            enable_hpo=False,
            run_final_test=True,
            generate_report=True,
            package_final_artifact=True,
        )
        assert rec.state in {RunState.COMPLETED, RunState.COMPLETED_WITH_WARNINGS}
        assert rec.selection_record is not None
        assert rec.selection_record.final_test_completed is True
        assert rec.report is not None
        assert rec.diagnostics.get("packaging_status") == "verified"

        # Verify raw PII never reached LLM prompts
        assert all("example.test" not in p for p in mock_llm.prompts)

        # Verify S3 bundle contains preprocessor + estimator and predicts cleanly on raw-like input
        art_id = rec.diagnostics["artifact_id"]
        bundle = art_mgr.export_verified_package(art_id)
        with zipfile.ZipFile(io.BytesIO(bundle.zip_bytes), "r") as zf:
            pipe = joblib.load(io.BytesIO(zf.read("model_pipeline.joblib")))
            assert "preprocessor" in pipe.named_steps
            assert "estimator" in pipe.named_steps
            preds = pipe.predict(pd.DataFrame([sample_row]))
            assert len(preds) == 1
    finally:
        repo.close()


@pytest.mark.integration
def test_t2_2_binary_multiclass_and_regression_e2e_with_missing_and_mixed_types(
    isolated_workspace: ManagedWorkspace, tmp_path: Path
) -> None:
    rng = np.random.default_rng(22)

    # 1. Binary classification with missing values + mixed types + synthetic PII
    bin_csv = tmp_path / "t22_bin.csv"
    with bin_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["age", "income", "segment", "email", "converted"])
        for i in range(60):
            age = "" if i % 9 == 0 else int(rng.integers(20, 65))
            inc = float(round(rng.uniform(25.0, 120.0), 2))
            seg = "" if i % 11 == 0 else ("smb", "ent", "consumer")[i % 3]
            email = f"fake{i}@example.test"
            y = 1 if (inc > 75.0 or i % 5 == 0) else 0
            w.writerow([age, inc, seg, email, y])
    _run_e2e_scenario(
        isolated_workspace,
        bin_csv,
        run_id="run_t22_bin",
        target="converted",
        objective="Predict binary conversion maximizing f1",
        task_hint=SupportedTaskHint.CLASSIFICATION,
        task_kind="binary",
        sample_row={"age": 34.0, "income": 85.0, "segment": "smb", "email": "x@example.test"},
    )

    # 2. Multiclass classification
    multi_csv = tmp_path / "t22_multi.csv"
    with multi_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["m1", "m2", "region", "tier"])
        for i in range(75):
            m1 = float(round(rng.normal(i % 3 * 2.0, 0.5), 3))
            m2 = "" if i % 10 == 0 else float(round(rng.uniform(0.0, 5.0), 3))
            reg = ("north", "south", "west")[i % 3]
            w.writerow([m1, m2, reg, i % 3])
    _run_e2e_scenario(
        isolated_workspace,
        multi_csv,
        run_id="run_t22_multi",
        target="tier",
        objective="Predict tier multiclass maximizing f1_macro",
        task_hint=SupportedTaskHint.CLASSIFICATION,
        task_kind="multiclass",
        sample_row={"m1": 2.1, "m2": 1.5, "region": "north"},
    )

    # 3. Regression with missing values + mixed types
    reg_csv = tmp_path / "t22_reg.csv"
    with reg_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sqft", "beds", "neighborhood", "price"])
        for i in range(60):
            sqft = "" if i % 8 == 0 else float(round(800.0 + i * 25.0 + rng.normal(0, 30), 1))
            beds = 2 + (i % 4)
            nb = ("east", "west", "central")[i % 3]
            price = round(100000.0 + (800.0 + i * 25.0) * 140.0 + beds * 15000.0, 2)
            w.writerow([sqft, beds, nb, price])
    _run_e2e_scenario(
        isolated_workspace,
        reg_csv,
        run_id="run_t22_reg",
        target="price",
        objective="Predict house price minimizing rmse",
        task_hint=SupportedTaskHint.REGRESSION,
        task_kind="regression",
        sample_row={"sqft": 1400.0, "beds": 3, "neighborhood": "east"},
    )
