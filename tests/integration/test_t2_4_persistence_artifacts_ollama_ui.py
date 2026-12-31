"""T2.4 — E1/S3 Round-Trips, UI Smoke Tests & Live Local Ollama Release Suite (XIV-156)."""

from __future__ import annotations

import csv
import io
import threading
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from agentic_automl.agents import AgentSettings, AutoMLOrchestrator, RunState
from agentic_automl.artifacts import (
    ArtifactError,
    ArtifactErrorCode,
    ArtifactLifecycleState,
    ArtifactManager,
)
from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.llm import (
    InferenceRequest,
    InferenceStatus,
    LLMMessage,
    LLMSettings,
    MessageRole,
    OllamaProvider,
    ResponseFormatMode,
    RuntimeStatus,
    StructuredOutputSpec,
)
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
from agentic_automl.ui import TaskSubmissionDraft, WorkspaceBackendService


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
            stdout="ok",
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


def _write_csv(path: Path, *, kind: str) -> Path:
    rng = np.random.default_rng(77)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if kind == "regression":
            w.writerow(["x1", "x2", "group", "y"])
            for i in range(60):
                x1 = float(round(10.0 + i * 1.5 + rng.normal(0, 0.5), 2))
                x2 = float(round(rng.uniform(1.0, 5.0), 2))
                grp = ("g1", "g2")[i % 2]
                y = round(20.0 + 2.5 * x1 - 1.2 * x2, 2)
                w.writerow([x1, x2, grp, y])
        else:
            w.writerow(["f1", "f2", "tier", "churn"])
            for i in range(60):
                f1 = float(round(rng.normal(0.0, 1.0), 3))
                f2 = float(round(rng.uniform(0.0, 10.0), 2))
                tier = ("basic", "pro")[i % 2]
                y = 1 if (f2 > 5.0 and f1 > -0.2) or i % 6 == 0 else 0
                w.writerow([f1, f2, tier, y])
    return path


@pytest.mark.integration
def test_t2_4_e1_s3_roundtrip_smoke_test_separation_and_ui_apptest(
    isolated_workspace: ManagedWorkspace, tmp_path: Path
) -> None:
    csv_path = _write_csv(tmp_path / "t24_offline.csv", kind="classification")
    sbx = SandboxManager(isolated_workspace, adapter=_InProcessOptionAAdapter())
    backend = WorkspaceBackendService(
        isolated_workspace, training_controller=TrainingController(sbx)
    )
    try:
        intake = backend.ingest_uploaded_csv(csv_path.read_bytes(), filename="t24.csv")
        assert intake.version_record is not None
        ver = intake.version_record

        receipt = backend.submit_run(
            TaskSubmissionDraft(
                dataset_id=ver.dataset_id,
                version_id=ver.version_id,
                objective_original="Predict churn maximizing f1",
                target_column="churn",
                target_confirmed_by_user=True,
                task_hint_override="classification",
                run_final_test=True,
                package_final_artifact=True,
            ),
            idempotency_key="t24_offline_001",
            run_in_background=False,
            split_config=SplitConfig(n_splits=3),
        )
        arts = backend.list_run_artifacts(receipt.run_id)
        assert len(arts) == 1
        art = arts[0]
        assert art.lifecycle_state == ArtifactLifecycleState.VERIFIED_AVAILABLE
        assert art.verified is True

        # Export bundle & verify standalone inference smoke test
        bundle = backend.export_verified_artifact(art.artifact_id)
        with zipfile.ZipFile(io.BytesIO(bundle.zip_bytes), "r") as zf:
            names = set(zf.namelist())
            assert "model_pipeline.joblib" in names
            assert "manifest.json" in names
            pipe = joblib.load(io.BytesIO(zf.read("model_pipeline.joblib")))
            pred = pipe.predict(pd.DataFrame({"f1": [0.5], "f2": [8.0], "tier": ["pro"]}))
            assert len(pred) == 1

        # Reject loading unknown untrusted artifact ID
        with pytest.raises(ArtifactError) as exc_unknown:
            backend.export_verified_artifact("untrusted_external_artifact")
        assert exc_unknown.value.error_info.code in {
            ArtifactErrorCode.ARTIFACT_NOT_FOUND.value,
            ArtifactErrorCode.UNTRUSTED_ARTIFACT.value,
            ArtifactErrorCode.EXPORT_FORBIDDEN.value,
        }

        # Smoke Streamlit AppTest across core pages
        app_path = (
            Path(__file__).resolve().parents[2] / "src" / "agentic_automl" / "ui" / "app.py"
        )
        for page in ("Workspace & Submit", "Run History", "Results Dashboard", "Model Artifacts"):
            at = AppTest.from_file(str(app_path), default_timeout=15.0)
            at.session_state["_backend_service"] = backend
            at.session_state["selected_run_id"] = receipt.run_id
            at.session_state["nav_page"] = page
            at.run()
            assert not at.exception
    finally:
        backend.close()


@pytest.mark.ollama
@pytest.mark.integration
def test_t2_4_live_local_ollama_classification_and_regression_e2e(
    isolated_workspace: ManagedWorkspace, tmp_path: Path
) -> None:
    """Required T2.4 release test: live local Ollama E2E classification + regression."""
    provider = OllamaProvider(LLMSettings())
    readiness = provider.check_readiness(force_refresh=True)
    assert readiness.is_ready is True, f"Local Ollama not ready: {readiness}"

    sbx = SandboxManager(
        isolated_workspace, settings=SandboxSettings(), adapter=_InProcessOptionAAdapter()
    )
    tc = TrainingController(sbx)
    repo = ExperimentRepository(isolated_workspace)
    art_mgr = ArtifactManager(isolated_workspace)
    dm = DatasetManager(isolated_workspace)
    priv = PrivacyController(isolated_workspace, dm)
    try:
        for kind, target, hint, obj in (
            (
                "classification",
                "churn",
                SupportedTaskHint.CLASSIFICATION,
                "Predict binary churn maximizing f1",
            ),
            (
                "regression",
                "y",
                SupportedTaskHint.REGRESSION,
                "Predict numeric target y minimizing rmse",
            ),
        ):
            csv_path = _write_csv(tmp_path / f"t24_live_{kind}.csv", kind=kind)
            intake = dm.ingest_local_path(csv_path)
            assert intake.version_record is not None
            ver = intake.version_record
            profile = DatasetProfiler().profile_dataset(
                dm, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column=target
            )
            req = build_normalized_request(
                request_id=f"req_t24_live_{kind}",
                version_record=ver,
                objective_original=obj,
                target_column=target,
                target_confirmed_by_user=True,
                task_hint_override=hint,
            )
            task = TaskAnalyzer().assess(req, profile)
            priv_assessment = priv.assess_and_sanitize(
                dataset_id=ver.dataset_id, version_id=ver.version_id, profile=profile
            )
            orch = AutoMLOrchestrator(
                workspace=isolated_workspace,
                settings=AgentSettings(a1_max_candidates=2, a1_max_total_experiments=6),
                llm_provider=provider,
                privacy_controller=priv,
                training_controller=tc,
                experiment_repository=repo,
                artifact_manager=art_mgr,
            )
            rec = orch.run_workflow(
                run_id=f"run_t24_live_{kind}",
                correlation_id=f"corr_t24_live_{kind}",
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
            assert rec.state in {RunState.COMPLETED, RunState.COMPLETED_WITH_WARNINGS}, (
                f"{kind} live run failed: warnings={rec.warnings}, error={rec.error}"
            )
            assert rec.selection_record is not None
            assert rec.selection_record.final_test_completed is True
            assert rec.report is not None
            assert rec.diagnostics.get("e1_persisted") is True
            assert rec.diagnostics.get("packaging_status") == "verified"
    finally:
        repo.close()


@pytest.mark.ollama
@pytest.mark.integration
def test_t2_4_live_local_ollama_runtime_failure_handling() -> None:
    """Verify structured error handling when model is missing or endpoint is down."""
    # 1. Running Ollama server with missing model name -> structured failure
    missing_provider = OllamaProvider(LLMSettings(model_name="nonexistent-model-t24:latest"))
    r_missing = missing_provider.check_readiness(force_refresh=True)
    assert r_missing.runtime_status == RuntimeStatus.AVAILABLE
    assert r_missing.is_ready is False

    # 2. Dead loopback endpoint -> structured UNAVAILABLE without crash
    dead_provider = OllamaProvider(LLMSettings(endpoint="http://127.0.0.1:59999"))
    r_dead = dead_provider.check_readiness(force_refresh=True)
    assert r_dead.runtime_status == RuntimeStatus.UNAVAILABLE
    resp = dead_provider.infer(
        InferenceRequest(
            request_id="req_dead_01",
            run_id="run_dead_01",
            correlation_id="corr_dead_01",
            requester="T2.4",
            messages=(LLMMessage(role=MessageRole.USER, content="hello"),),
            response_format=StructuredOutputSpec(
                mode=ResponseFormatMode.JSON_OBJECT,
                schema_name="t24.ping",
                schema_version="1.0",
            ),
        )
    )
    assert resp.status == InferenceStatus.FAILED
    assert resp.error is not None
