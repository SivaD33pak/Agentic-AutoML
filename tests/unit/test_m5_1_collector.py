"""Tests for M5.1 — Authoritative Evidence Collection & Schema Normalization (XIV-110)."""

from __future__ import annotations

from agentic_automl.contracts import ArtifactKind, ArtifactReference, DatasetReference
from agentic_automl.reporting import ResultCollector


class _FakeExternalHistory:
    def list_artifact_references(self, run_id: str):
        return [
            ArtifactReference(
                artifact_id="art_s3_model",
                kind=ArtifactKind.MODEL_PIPELINE,
                logical_name="model.zip",
                run_id=run_id,
                logical_locator="artifacts/models/model.zip",
            )
        ]

    def get_run_metadata(self, run_id: str):
        return {"run_id": run_id, "persisted": True}


class _FailingExternalHistory:
    def list_artifact_references(self, run_id: str):
        raise RuntimeError("sqlite unavailable")

    def get_run_metadata(self, run_id: str):
        return None


def test_collector_flags_missing_evidence_without_fabricating_and_consumes_e1() -> None:
    ds = DatasetReference(
        dataset_id="ds_m5_1",
        dataset_version="v1",
        fingerprint_sha256="a" * 64,
        row_count=50,
        column_count=4,
    )
    bundle = ResultCollector().collect(
        run_id="run_m5_1",
        correlation_id="corr_m5_1",
        external_history=_FakeExternalHistory(),
    )
    codes = {i.code for i in bundle.issues}
    assert "M5.MISSING_D2_PROFILE" in codes
    assert "M5.MISSING_D3_TASK" in codes
    assert "M5.MISSING_M3_SELECTION" in codes
    assert len(bundle.artifact_references) == 1
    assert bundle.artifact_references[0].artifact_id == "art_s3_model"
    assert bundle.external_run_metadata == {"run_id": "run_m5_1", "persisted": True}

    # Failing external E1 lookup degrades to warning issue rather than crashing.
    bundle_err = ResultCollector().collect(
        run_id="run_m5_1",
        correlation_id="corr_m5_1",
        external_history=_FailingExternalHistory(),
    )
    assert any(i.code == "M5.EXTERNAL_E1_ARTIFACTS_FAILED" for i in bundle_err.issues)
    assert ds.dataset_id == "ds_m5_1"
