"""Tests for F3.4 — ArtifactReference and JSON contract validation (XIV-18)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from agentic_automl.contracts import (
    ArtifactKind,
    ArtifactReference,
    ChecksumInfo,
    ContractMetadata,
    ContractValidationError,
    ErrorCategory,
    ErrorInfo,
    EventCategory,
    RunContext,
    RunContextSnapshot,
    RunEvent,
    UnsupportedContractVersionError,
    deserialize_contract_json,
    serialize_contract_json,
    wrap_error,
)


def test_artifact_reference_validation_and_safe_locator_boundaries() -> None:
    ref = ArtifactReference(
        artifact_id="art_model_001",
        kind=ArtifactKind.MODEL_PIPELINE,
        logical_name="final_selected_model",
        artifact_version="1.0.0",
        format_version="sklearn-1.5",
        run_id="run_001",
        experiment_id="exp_001",
        candidate_id="cand_001",
        checksum=ChecksumInfo(digest="A" * 64),
        logical_locator="models/exp_001/model_bundle.zip",
        extra_metadata={"compressed": True},
    )
    assert ref.checksum is not None
    assert ref.checksum.digest == "a" * 64

    unsafe_locators = [
        "/etc/passwd",
        "/var/lib/automl/model.pkl",
        "C:\\workspace\\artifacts\\model.pkl",
        "\\\\server\\share\\model.pkl",
        "~/artifacts/model.pkl",
        "../outside/model.pkl",
        "models\\model.pkl",
        "file:///tmp/model.pkl",
    ]
    for bad_locator in unsafe_locators:
        with pytest.raises(ValidationError):
            ArtifactReference(
                artifact_id="art_bad",
                kind=ArtifactKind.MODEL_PIPELINE,
                logical_name="bad_model",
                logical_locator=bad_locator,
            )

    with pytest.raises(ValidationError):
        ArtifactReference(
            artifact_id="art_bad_name",
            kind=ArtifactKind.MODEL_PIPELINE,
            logical_name="dir/bad_name",
        )


def test_json_round_trips_for_all_shared_contracts() -> None:
    fixed_time = datetime(2026, 12, 30, 8, 30, 0, tzinfo=UTC)
    meta = ContractMetadata(
        schema_name="f3.contract_metadata",
        created_at=fixed_time,
        producer="F3.test",
        run_id="run_001",
        correlation_id="corr_001",
    )
    assert deserialize_contract_json(ContractMetadata, serialize_contract_json(meta)) == meta

    art = ArtifactReference(
        artifact_id="art_001",
        kind=ArtifactKind.REPORT_HTML,
        logical_name="experiment_report",
        run_id="run_001",
        checksum=ChecksumInfo(digest="0123456789abcdef" * 4),
        logical_locator="reports/run_001/report.html",
        created_at=fixed_time,
        extra_metadata={"pages": 1, "sections": ["summary", "metrics"]},
    )
    art_round = deserialize_contract_json(
        ArtifactReference,
        serialize_contract_json(art),
        expected_schema_name="f3.artifact_reference",
    )
    assert art_round == art
    with pytest.raises(TypeError):
        art_round.extra_metadata["pages"] = 2  # type: ignore[index]

    root_err = ErrorInfo(
        code="F2.INFERENCE_TIMEOUT",
        category=ErrorCategory.PROVIDER,
        message="Timed out",
        retryable=True,
        run_id="run_001",
        correlation_id="corr_001",
        occurred_at=fixed_time,
    )
    wrapped = wrap_error(
        root_err,
        code="A1.PLANNING_FAILED",
        message="Planning timed out",
        producer="A1",
        details={"attempt": 1},
        occurred_at=fixed_time,
    )
    err_round = deserialize_contract_json(
        ErrorInfo,
        serialize_contract_json(wrapped),
        expected_schema_name="f3.error_info",
    )
    assert err_round == wrapped

    ev = RunEvent(
        event_type="workflow.failed",
        category=EventCategory.ERROR,
        occurred_at=fixed_time,
        producer="A1",
        run_id="run_001",
        correlation_id="corr_001",
        payload={"stage": "planning", "retry_exhausted": True},
        error=wrapped,
    )
    assert (
        deserialize_contract_json(
            RunEvent,
            serialize_contract_json(ev),
            expected_schema_name="f3.run_event",
        )
        == ev
    )

    ctx = RunContext(
        run_id="run_001",
        correlation_id="corr_001",
        artifact_references=(art,),
        execution_summary={"nested": {"score": 0.9}},
        created_at=fixed_time,
        updated_at=fixed_time,
    )
    snap = RunContextSnapshot(
        snapshot_id="snap_000",
        sequence_number=0,
        context=ctx,
        recorded_at=fixed_time,
    )
    snap_round = deserialize_contract_json(
        RunContextSnapshot,
        serialize_contract_json(snap),
        expected_schema_name="f3.run_context_snapshot",
    )
    assert snap_round == snap
    with pytest.raises(TypeError):
        snap_round.context.execution_summary["nested"]["score"] = 0.0  # type: ignore[index]


def test_json_deserialization_rejects_malformed_unsupported_version_and_bad_schema() -> None:
    with pytest.raises(ContractValidationError, match="Malformed contract JSON"):
        deserialize_contract_json(ArtifactReference, "{not valid json")

    with pytest.raises(ContractValidationError, match="Malformed contract JSON"):
        deserialize_contract_json(
            ArtifactReference,
            '{"artifact_id":"art_1","kind":"other","logical_name":"x","extra_metadata":{"v":NaN}}',
        )

    unsupported_payload = (
        '{"metadata":{"schema_name":"f3.artifact_reference","schema_version":"9.0"},'
        '"artifact_id":"art_1","kind":"other","logical_name":"report"}'
    )
    with pytest.raises(UnsupportedContractVersionError) as exc_info:
        deserialize_contract_json(
            ArtifactReference,
            unsupported_payload,
            expected_schema_name="f3.artifact_reference",
        )
    assert exc_info.value.found_version == "9.0"

    wrong_schema_payload = (
        '{"metadata":{"schema_name":"p1.pipeline_spec","schema_version":"1.0"},'
        '"artifact_id":"art_1","kind":"other","logical_name":"report"}'
    )
    with pytest.raises(ContractValidationError, match="Unexpected contract schema_name"):
        deserialize_contract_json(
            ArtifactReference,
            wrong_schema_payload,
            expected_schema_name="f3.artifact_reference",
        )
