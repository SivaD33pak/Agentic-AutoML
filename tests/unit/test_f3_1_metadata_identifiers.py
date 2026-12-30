"""Tests for F3.1 — Shared metadata, schema versioning, UTC timestamps, and IDs (XIV-15)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

import agentic_automl.contracts as contracts
from agentic_automl.contracts import (
    CURRENT_CONTRACT_VERSION,
    IDENTIFIER_OWNERSHIP,
    ArtifactId,
    CandidateId,
    ContractMetadata,
    ContractValidationError,
    CorrelationContext,
    CorrelationId,
    ExperimentId,
    IdentifierKind,
    PlanId,
    RequestId,
    RunId,
    SnapshotId,
    TaskId,
    UnsupportedContractVersionError,
    assert_supported_version,
    validate_identifier,
    validate_schema_version,
)


class _AllIdentifiersModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: RunId
    task_id: TaskId
    plan_id: PlanId
    candidate_id: CandidateId
    experiment_id: ExperimentId
    artifact_id: ArtifactId
    request_id: RequestId
    correlation_id: CorrelationId
    snapshot_id: SnapshotId


def test_metadata_defaults_and_utc_normalization() -> None:
    ist = timezone(timedelta(hours=5, minutes=30))
    aware_local = datetime(2026, 12, 30, 14, 0, 0, tzinfo=ist)
    meta = ContractMetadata(
        schema_name="a2.experiment_plan",
        created_at=aware_local,
        producer="A2.planner",
        run_id="run_001",
        correlation_id="corr_001",
        request_id="req_001",
    )
    assert meta.schema_version == CURRENT_CONTRACT_VERSION
    assert meta.created_at.tzinfo == UTC
    assert meta.created_at.hour == 8
    assert meta.created_at.minute == 30


def test_metadata_rejects_naive_datetime_and_invalid_schema_name() -> None:
    naive = datetime(2026, 12, 30, 14, 0, 0)
    with pytest.raises(ValidationError, match="timezone-aware"):
        ContractMetadata(schema_name="a2.plan", created_at=naive)

    with pytest.raises(ValidationError):
        ContractMetadata(schema_name="123invalid")

    with pytest.raises(ValidationError):
        ContractMetadata(schema_name="a2/bad")


def test_schema_version_validation_and_unsupported_version_rejection() -> None:
    assert validate_schema_version("1.0") == "1.0"

    with pytest.raises(UnsupportedContractVersionError) as exc_info:
        validate_schema_version("2.0", schema_name="p1.pipeline_spec")
    assert exc_info.value.found_version == "2.0"
    assert exc_info.value.supported_versions == ("1.0",)
    assert exc_info.value.schema_name == "p1.pipeline_spec"

    with pytest.raises(ContractValidationError, match="MAJOR.MINOR"):
        validate_schema_version("v1")

    meta = ContractMetadata(schema_name="f3.run_context")
    assert_supported_version(meta, expected_schema_name="f3.run_context")
    with pytest.raises(ContractValidationError, match="Unexpected contract schema_name"):
        assert_supported_version(meta, expected_schema_name="p1.pipeline_spec")


def test_all_identifier_types_validate_and_reject_invalid_values() -> None:
    model = _AllIdentifiersModel(
        run_id="  run_2026_001  ",
        task_id="task-01",
        plan_id="plan.v1",
        candidate_id="cand_001",
        experiment_id="exp_001",
        artifact_id="art_001",
        request_id="req_001",
        correlation_id="corr_001",
        snapshot_id="snap_000",
    )
    assert model.run_id == "run_2026_001"

    bad_values = [
        "",
        "   ",
        "ab",
        "-badstart",
        "has space",
        "dir/file",
        "dir\\file",
        "a..b",
        "user@example.com",
        "bad\x00id",
        "bad\nid",
        "a" * 129,
    ]
    for bad in bad_values:
        with pytest.raises(ValueError):
            validate_identifier(bad, kind=IdentifierKind.RUN)
        with pytest.raises(ValidationError):
            _AllIdentifiersModel(
                run_id=bad,
                task_id="task_01",
                plan_id="plan_01",
                candidate_id="cand_01",
                experiment_id="exp_01",
                artifact_id="art_01",
                request_id="req_01",
                correlation_id="corr_01",
                snapshot_id="snap_000",
            )


def test_identifier_ownership_and_no_central_id_generator() -> None:
    assert set(IDENTIFIER_OWNERSHIP.keys()) == set(IdentifierKind)
    assert IDENTIFIER_OWNERSHIP[IdentifierKind.RUN].owner == "A1"
    assert IDENTIFIER_OWNERSHIP[IdentifierKind.PLAN].owner == "A2"
    assert IDENTIFIER_OWNERSHIP[IdentifierKind.EXPERIMENT].owner == "E1"
    assert IDENTIFIER_OWNERSHIP[IdentifierKind.ARTIFACT].owner == "S3"
    assert all(spec.retry_invariant for spec in IDENTIFIER_OWNERSHIP.values())

    with pytest.raises(TypeError):
        IDENTIFIER_OWNERSHIP[IdentifierKind.RUN] = IDENTIFIER_OWNERSHIP[IdentifierKind.TASK]  # type: ignore[index]

    forbidden_generators = ("generate_id", "next_id", "create_run_id", "new_id")
    for name in forbidden_generators:
        assert not hasattr(contracts, name)


def test_logical_identity_remains_stable_in_correlation_context() -> None:
    ctx = CorrelationContext(
        run_id="run_abc123",
        correlation_id="corr_abc123",
        request_id="req_abc123",
        task_id="task_plan_01",
    )
    with pytest.raises(ValidationError):
        ctx.task_id = "task_plan_02"  # type: ignore[misc]
    assert ctx.task_id == "task_plan_01"


def test_compound_sensitive_keys_rejected_while_benign_token_telemetry_allowed() -> None:
    from agentic_automl.contracts.metadata import freeze_safe_mapping

    for bad_key in ("llm_api_key", "rsa_private_key", "sample_raw_rows", "user_access_key"):
        with pytest.raises(ValueError, match="Sensitive metadata key"):
            freeze_safe_mapping({bad_key: "value"})

    safe = freeze_safe_mapping(
        {
            "prompt_tokens": 120,
            "completion_tokens": 45,
            "total_tokens": 165,
            "token_count": 165,
        }
    )
    assert safe["total_tokens"] == 165
