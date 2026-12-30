"""Tests for D4.5 — Fail-closed pre-release validation and safe audit records (XIV-43)."""

from __future__ import annotations

import ast
import io
import logging
from pathlib import Path

import pytest

from agentic_automl.config import AppSettings, LogFormat, ManagedWorkspace, configure_logging
from agentic_automl.data import (
    AccuracyLabel,
    AccuracyResultMetadata,
    DatasetManager,
    DatasetProfiler,
    ProfilingStatus,
)
from agentic_automl.llm import (
    HttpResponse,
    LLMSettings,
    OllamaProvider,
    ResponseFormatMode,
    StructuredOutputSpec,
)
from agentic_automl.privacy import (
    D4F2InferenceGate,
    DestinationKind,
    PrivacyController,
    PrivacyError,
    PrivacyErrorCode,
    ValidationOutcome,
    evaluate_destination_policy,
    validate_candidate_context,
)


@pytest.mark.unit
def test_fail_closed_validation_blocks_leakage_missing_mapping_and_incomplete_profile(
    isolated_workspace: ManagedWorkspace,
    synthetic_pii_csv: Path,
    tmp_path: Path,
) -> None:
    log_stream = io.StringIO()
    configure_logging(
        AppSettings(
            environment="testing",
            workspace_root=tmp_path / "audit_logs",
            log_format=LogFormat.JSON,
            log_level="INFO",
        ),
        stream=log_stream,
    )
    logging.getLogger("agentic_automl.privacy").setLevel(logging.INFO)

    manager = DatasetManager(isolated_workspace)
    ver = manager.ingest_local_path(synthetic_pii_csv).version_record
    assert ver is not None
    prof = DatasetProfiler().profile_dataset(
        manager, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="approved"
    )
    controller = PrivacyController(isolated_workspace, manager)

    # 1. Incomplete D2 profile blocks release fail-closed.
    bad_prof = prof.model_copy(
        update={
            "status": ProfilingStatus.FAILED,
            "schema_accuracy": AccuracyResultMetadata(
                label=AccuracyLabel.INCOMPLETE,
                method="interrupted",
                reason="Profile scan interrupted",
            ),
        }
    )
    blocked_prof = controller.assess_and_sanitize(
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        profile=bad_prof,
    )
    assert blocked_prof.llm_context_release_authorized is False
    assert blocked_prof.validation.outcome == ValidationOutcome.BLOCKED

    # 2. Successful assessment produces safe audit record without raw values or mappings.
    ok_assessment = controller.assess_and_sanitize(
        dataset_id=ver.dataset_id,
        version_id=ver.version_id,
        profile=prof,
    )
    assert ok_assessment.llm_context_release_authorized is True
    audit_json = ok_assessment.audit_record.model_dump_json()
    assert "synthetic.user00@example.test" not in audit_json
    assert "555-0100" not in audit_json
    assert "alias_to_original" not in audit_json
    assert "synthetic.user00@example.test" not in log_stream.getvalue()

    # 3. Candidate prompt with raw email/sensitive column name/mapping_id blocks before F2.
    gate = D4F2InferenceGate(
        OllamaProvider(
            LLMSettings(),
            transport=lambda *a, **k: HttpResponse(200, "{}"),  # pragma: no cover
        ),
        controller,
    )
    for bad_prompt in (
        "Inspect email column please",
        "Inspect EMAIL column please",
        "Check synthetic.user01@example.test",
        "Leaked original_to_alias dict",
        f"Using mapping {ok_assessment.mapping_reference.mapping_id}",  # type: ignore[union-attr]
    ):
        with pytest.raises(PrivacyError) as exc_leak:
            gate.infer_with_sanitized_context(
                request_id="req_leak",
                run_id="run_leak",
                correlation_id="corr_leak",
                requester="A2.planner",
                profile=prof,
                assessment=ok_assessment,
                system_prompt="Plan",
                user_instruction=bad_prompt,
                response_format=StructuredOutputSpec(
                    mode=ResponseFormatMode.JSON_OBJECT,
                    schema_name="a2.plan",
                    schema_version="1.0",
                ),
            )
        assert exc_leak.value.error_info.code == PrivacyErrorCode.VALIDATION_FAILED.value

    # 4. Missing protected mapping on disk causes fail-closed block.
    controller.delete_mappings(ver.dataset_id, (ver.version_id,))
    missing_map_check = validate_candidate_context(
        profile=prof,
        classifications=ok_assessment.classifications,
        sanitized_context=ok_assessment.sanitized_context,
        mapping_reference=ok_assessment.mapping_reference,
        mapping_store=controller.mapping_store,
        destination_decision=evaluate_destination_policy(
            DestinationKind.LOCAL_LLM, "http://127.0.0.1:11434"
        ),
        raw_tokens_by_col={},
    )
    assert missing_map_check.passed is False
    assert missing_map_check.outcome == ValidationOutcome.BLOCKED


@pytest.mark.unit
def test_privacy_package_ast_boundary_isolation() -> None:
    privacy_dir = Path(__file__).resolve().parents[2] / "src" / "agentic_automl" / "privacy"
    forbidden = {
        "sklearn",
        "docker",
        "streamlit",
        "sqlite3",
        "optuna",
        "shap",
        "pipelines",
        "sandbox",
    }
    for py_file in sorted(privacy_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, f"{py_file.name} imported forbidden module {top}"
                    assert not alias.name.startswith("agentic_automl.pipelines")
                    assert not alias.name.startswith("agentic_automl.sandbox")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden, f"{py_file.name} imported forbidden module {top}"
                assert not node.module.startswith("agentic_automl.pipelines")
                assert not node.module.startswith("agentic_automl.sandbox")
