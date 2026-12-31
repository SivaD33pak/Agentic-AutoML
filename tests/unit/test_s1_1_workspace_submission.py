"""Tests for S1.1 — Streamlit Workspace & Validated Task Submission (XIV-132)."""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import DataErrorCode
from agentic_automl.llm import HttpResponse, LLMSettings, OllamaProvider
from agentic_automl.sandbox import (
    EffectiveResourceLimits,
    RawContainerRun,
    SandboxManager,
)
from agentic_automl.sandbox.worker_entry import main as worker_main
from agentic_automl.training import SplitConfig, TrainingController
from agentic_automl.ui import TaskSubmissionDraft, WorkspaceBackendService
from agentic_automl.ui.app import create_default_backend, resolve_startup_llm_provider


class _InProcessAdapter:
    def check_image_available(self, image: str) -> tuple[bool, str | None]:
        return True, None

    def cleanup_container(self, container_name: str) -> tuple[bool, str | None]:
        return True, None

    def run_container(
        self,
        *,
        container_name: str,
        request: object,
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
            duration_seconds=0.01,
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


def _sample_csv_bytes(rows: int = 24) -> bytes:
    lines = ["f1,f2,target"]
    for i in range(rows):
        lines.append(f"{float(i % 7) + 1.0},{(i * 3) % 5},{1 if i % 3 == 0 else 0}")
    return "\n".join(lines).encode("utf-8")


@pytest.mark.unit
def test_s1_1_d1_delegated_validation_budget_and_idempotent_submission(
    isolated_workspace: ManagedWorkspace,
) -> None:
    sbx = SandboxManager(isolated_workspace, adapter=_InProcessAdapter())
    backend = WorkspaceBackendService(
        isolated_workspace,
        training_controller=TrainingController(sbx),
    )
    try:
        budget = backend.get_budget_visibility()
        assert budget.max_candidates >= 1
        assert budget.run_timeout_seconds > 0

        intake = backend.ingest_uploaded_csv(_sample_csv_bytes(), filename="ws_test.csv")
        assert intake.accepted is True
        assert intake.version_record is not None
        ver = intake.version_record

        # 1. Invalid target column fails strictly via D1 contract (no competing UI validator)
        bad_draft = TaskSubmissionDraft(
            dataset_id=ver.dataset_id,
            version_id=ver.version_id,
            objective_original="Classify target",
            target_column="nonexistent_col",
            target_confirmed_by_user=True,
        )
        bad_val = backend.validate_and_normalize_task(bad_draft)
        assert bad_val.valid is False
        assert bad_val.error is not None
        assert bad_val.error.code == DataErrorCode.INVALID_TARGET.value

        # 2. Unsupported task (clustering) rejected via D1 contract
        unsup_draft = TaskSubmissionDraft(
            dataset_id=ver.dataset_id,
            version_id=ver.version_id,
            objective_original="Run k-means clustering on these samples",
            target_column="target",
            target_confirmed_by_user=True,
        )
        unsup_val = backend.validate_and_normalize_task(unsup_draft)
        assert unsup_val.valid is False
        assert unsup_val.error is not None
        assert unsup_val.error.code == DataErrorCode.UNSUPPORTED_OBJECTIVE.value

        # 3. Valid submission correlates request_id and run_id & deduplicates repeat clicks
        good_draft = TaskSubmissionDraft(
            dataset_id=ver.dataset_id,
            version_id=ver.version_id,
            objective_original="Classify binary target accurately",
            target_column="target",
            target_confirmed_by_user=True,
            task_hint_override="classification",
            package_final_artifact=False,
        )
        good_val = backend.validate_and_normalize_task(good_draft, request_id="req_s11_001")
        assert good_val.valid is True
        assert "Local-only MVP" in good_val.privacy_notice

        rec1 = backend.submit_run(
            good_draft,
            idempotency_key="click_once_001",
            request_id="req_s11_001",
            run_in_background=False,
            split_config=SplitConfig(n_splits=3),
        )
        rec2 = backend.submit_run(
            good_draft,
            idempotency_key="click_once_001",
            request_id="req_s11_001",
            run_in_background=False,
        )
        assert rec1.deduplicated is False
        assert rec2.deduplicated is True
        assert rec1.run_id == rec2.run_id
        assert rec1.request_id == "req_s11_001"
    finally:
        backend.close()


class _ReadyOllamaTransport:
    def request(
        self,
        method: str,
        url: str,
        *,
        payload: Mapping[str, Any] | None = None,
        timeout_seconds: float,
    ) -> HttpResponse:
        if url.endswith("/api/tags"):
            return HttpResponse(
                status_code=200,
                body=json.dumps({"models": [{"name": "qwen2.5:3b", "digest": "sha256:abc"}]}),
            )
        if url.endswith("/api/version"):
            return HttpResponse(status_code=200, body=json.dumps({"version": "0.40.21"}))
        return HttpResponse(status_code=404, body="{}")


class _OfflineOllamaTransport:
    def request(
        self,
        method: str,
        url: str,
        *,
        payload: Mapping[str, Any] | None = None,
        timeout_seconds: float,
    ) -> HttpResponse:
        raise ConnectionRefusedError("Ollama daemon not running")


@pytest.mark.unit
def test_app_startup_ollama_auto_wiring_and_offline_fallback(
    isolated_workspace: ManagedWorkspace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AGENTIC_AUTOML_WORKSPACE_ROOT", str(isolated_workspace.root))
    llm_settings = LLMSettings(model_name="qwen2.5:3b")

    # 1. Live Ollama ready -> wires OllamaProvider onto default backend
    provider, report = resolve_startup_llm_provider(
        llm_settings, transport=_ReadyOllamaTransport()
    )
    assert isinstance(provider, OllamaProvider)
    assert report is not None and report.is_ready is True

    ready_backend = create_default_backend(
        llm_settings=llm_settings, transport=_ReadyOllamaTransport()
    )
    try:
        assert isinstance(ready_backend._orchestrator._planner._llm, OllamaProvider)
        assert "ready" in ready_backend.startup_llm_caption
    finally:
        ready_backend.close()

    # 2. Ollama offline -> non-blocking fallback to deterministic llm_provider=None
    off_provider, off_report = resolve_startup_llm_provider(
        llm_settings, transport=_OfflineOllamaTransport()
    )
    assert off_provider is None
    assert off_report is not None and off_report.is_ready is False

    fallback_backend = create_default_backend(
        llm_settings=llm_settings, transport=_OfflineOllamaTransport()
    )
    try:
        assert fallback_backend._orchestrator._planner._llm is None
        assert "Fallback" in fallback_backend.startup_llm_caption
    finally:
        fallback_backend.close()
