"""Tests for D4.3 — Adaptive LLM sanitization, mapping isolation, and D1 deletion (XIV-41)."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import DatasetManager, DatasetProfiler, ExternalAckStatus
from agentic_automl.privacy import (
    ContextLevel,
    PrivacyError,
    PrivacyErrorCode,
    ProtectedMappingStore,
    SanitizationMethod,
    build_sanitized_context,
    classify_and_apply_overrides,
    detect_sensitive_fields,
)


@pytest.mark.unit
def test_metadata_only_vs_sanitized_samples_and_mapping_isolation(
    isolated_workspace: ManagedWorkspace,
    synthetic_pii_csv: Path,
) -> None:
    manager = DatasetManager(isolated_workspace)
    ver = manager.ingest_local_path(synthetic_pii_csv).version_record
    assert ver is not None
    csv_path = manager.resolve_version_file(ver.dataset_id, ver.version_id)
    original_bytes = csv_path.read_bytes()

    prof = DatasetProfiler().profile_dataset(
        manager, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="approved"
    )
    report, _ = detect_sensitive_fields(
        manager, dataset_id=ver.dataset_id, version_id=ver.version_id, profile=prof
    )
    classifications = classify_and_apply_overrides(prof, report, target_column="approved")
    mapping_store = ProtectedMappingStore(isolated_workspace)

    # 1. Default metadata-only context.
    payload_meta, map_ref = build_sanitized_context(
        manager,
        version_record=ver,
        profile=prof,
        classifications=classifications,
        mapping_store=mapping_store,
    )
    assert payload_meta.context_level == ContextLevel.METADATA_ONLY
    assert payload_meta.sanitized_samples == ()
    assert "synthetic.user00@example.test" not in payload_meta.model_dump_json()
    assert "alias_to_original" not in payload_meta.model_dump_json()
    assert map_ref.mapping_id not in payload_meta.model_dump_json()

    # 2. Sample inclusion without justification fails closed.
    with pytest.raises(PrivacyError) as exc_just:
        build_sanitized_context(
            manager,
            version_record=ver,
            profile=prof,
            classifications=classifications,
            mapping_store=mapping_store,
            include_samples=True,
        )
    assert exc_just.value.error_info.code == PrivacyErrorCode.SANITIZATION_FAILED.value

    # 3. Justified representative samples apply all requested transformations safely.
    payload_samples, _ = build_sanitized_context(
        manager,
        version_record=ver,
        profile=prof,
        classifications=classifications,
        mapping_store=mapping_store,
        include_samples=True,
        sample_justification="Illustrate numeric scaling range for planner",
        column_method_overrides={
            "email": SanitizationMethod.VALUE_SUPPRESSION,
            "phone": SanitizationMethod.TYPE_SUBSTITUTION,
            "record_idx": SanitizationMethod.EXCLUSION,
            "score": SanitizationMethod.GENERALIZATION,
        },
    )
    assert payload_samples.context_level == ContextLevel.METADATA_WITH_SANITIZED_SAMPLES
    assert len(payload_samples.sanitized_samples) == 5
    serialized = payload_samples.model_dump_json()
    assert "synthetic.user00@example.test" not in serialized
    assert "555-0100" not in serialized
    assert (
        "<REDACTED>" in serialized
        or "<TEXT_LIKE>" in serialized
        or "<CATEGORICAL>" in serialized
    )

    # Mapping is bound strictly to exact dataset version; cross-version reuse is denied.
    loaded_map = mapping_store.get_mapping(ver.dataset_id, ver.version_id)
    assert loaded_map.original_to_alias["email"].startswith("FEATURE_")
    assert (
        mapping_store.verify_reuse_applicability(
            source_dataset_id=ver.dataset_id,
            source_version_id=ver.version_id,
            target_dataset_id=ver.dataset_id,
            target_version_id="v2",
        )
        is False
    )

    # Original CSV never modified.
    assert csv_path.read_bytes() == original_bytes

    # D1 deletion coordination removes mapping and confirms cleanly.
    ack = mapping_store.delete_mappings(ver.dataset_id, (ver.version_id,))
    assert ack.status == ExternalAckStatus.CONFIRMED
    with pytest.raises(PrivacyError) as exc_missing:
        mapping_store.get_mapping(ver.dataset_id, ver.version_id)
    assert exc_missing.value.error_info.code == PrivacyErrorCode.MAPPING_UNAVAILABLE.value
