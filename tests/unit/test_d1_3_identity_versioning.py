"""Tests for D1.3 — Content identity, duplicate detection & versioning (XIV-26)."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import (
    AmbiguityKind,
    DataError,
    DataErrorCode,
    DatasetManager,
    DuplicateResolutionAction,
    DuplicateResolutionChoice,
)


@pytest.mark.unit
def test_identical_content_detected_independently_of_filename_and_reused(
    isolated_workspace: ManagedWorkspace,
) -> None:
    manager = DatasetManager(isolated_workspace)
    content = b"x1,x2,y\n1.0,2.0,0\n3.0,4.0,1\n"

    first = manager.ingest_bytes(content, filename="churn_jan.csv", dataset_name="customer_churn")
    assert first.accepted is True
    assert first.dataset_record is not None
    assert first.version_record is not None
    ds_id = first.dataset_record.dataset_id
    v1_id = first.version_record.version_id

    # Same content under a completely different filename triggers DUPLICATE_REUSE prompt.
    dup_prompt = manager.ingest_bytes(content, filename="renamed_copy.csv")
    assert dup_prompt.accepted is False
    assert dup_prompt.needs_confirmation is True
    assert AmbiguityKind.DUPLICATE_REUSE in dup_prompt.ambiguities
    assert dup_prompt.matched_dataset_id == ds_id
    assert dup_prompt.matched_version_id == v1_id
    assert dup_prompt.duplicate_match_kind == "exact_content"

    # Choosing REUSE_EXISTING returns existing version without creating duplicates.
    reused = manager.ingest_bytes(
        content,
        filename="renamed_copy.csv",
        duplicate_choice=DuplicateResolutionChoice(
            action=DuplicateResolutionAction.REUSE_EXISTING,
            target_dataset_id=ds_id,
            target_version_id=v1_id,
        ),
    )
    assert reused.accepted is True
    assert reused.reused_existing is True
    assert reused.dataset_record is not None
    assert reused.dataset_record.dataset_id == ds_id
    assert len(manager.list_datasets()) == 1

    # Choosing CREATE_SEPARATE creates a distinct dataset even with identical bytes.
    separate = manager.ingest_bytes(
        content,
        filename="separate_copy.csv",
        duplicate_choice=DuplicateResolutionChoice(
            action=DuplicateResolutionAction.CREATE_SEPARATE,
        ),
    )
    assert separate.accepted is True
    assert separate.dataset_record is not None
    assert separate.dataset_record.dataset_id != ds_id
    assert len(manager.list_datasets()) == 2


@pytest.mark.unit
def test_differing_content_version_replacement_preserves_historical_versions(
    isolated_workspace: ManagedWorkspace,
) -> None:
    manager = DatasetManager(isolated_workspace)
    v1_bytes = b"f1,f2,target\n1,2,0\n3,4,1\n"
    v2_bytes = b"f1,f2,target\n1,2,0\n3,4,1\n5,6,0\n"

    res1 = manager.ingest_bytes(v1_bytes, filename="sales.csv", dataset_name="sales_data")
    assert res1.accepted is True
    assert res1.dataset_record is not None
    assert res1.version_record is not None
    ds_id = res1.dataset_record.dataset_id

    # Same logical dataset name with changed content prompts VERSION_OR_SEPARATE.
    collision = manager.ingest_bytes(v2_bytes, filename="sales.csv", dataset_name="sales_data")
    assert collision.accepted is False
    assert collision.needs_confirmation is True
    assert AmbiguityKind.VERSION_OR_SEPARATE in collision.ambiguities
    assert collision.matched_dataset_id == ds_id

    # Explicit NEW_VERSION creates v2 and keeps v1 intact for historical experiments.
    res2 = manager.ingest_bytes(
        v2_bytes,
        filename="sales_v2.csv",
        dataset_name="sales_data",
        duplicate_choice=DuplicateResolutionChoice(
            action=DuplicateResolutionAction.NEW_VERSION,
            target_dataset_id=ds_id,
        ),
    )
    assert res2.accepted is True
    assert res2.dataset_record is not None
    assert res2.version_record is not None
    assert res2.dataset_record.current_version_id == "v2"
    assert len(res2.dataset_record.versions) == 2

    v1_path = manager.resolve_version_file(ds_id, "v1")
    v2_path = manager.resolve_version_file(ds_id, "v2")
    assert v1_path.read_bytes() == v1_bytes
    assert v2_path.read_bytes() == v2_bytes

    # Restart simulation: a brand-new DatasetManager reads persisted registry cleanly.
    restarted = DatasetManager(isolated_workspace)
    v1_selected = restarted.select_managed_dataset(ds_id, version_id="v1")
    assert v1_selected.version_record is not None
    assert v1_selected.version_record.parsing.row_count == 2


@pytest.mark.unit
def test_corrupt_stored_dataset_detected_on_managed_selection(
    isolated_workspace: ManagedWorkspace,
) -> None:
    manager = DatasetManager(isolated_workspace)
    res = manager.ingest_bytes(b"a,b\n1,0\n2,1\n", filename="integrity.csv")
    assert res.dataset_record is not None
    assert res.version_record is not None

    stored_path = Path(isolated_workspace.root) / res.version_record.storage_locator
    stored_path.write_bytes(b"a,b\n1,9\n2,1\n")

    with pytest.raises(DataError) as exc_info:
        manager.select_managed_dataset(res.dataset_record.dataset_id)
    assert exc_info.value.error_info.code == DataErrorCode.INTEGRITY_FAILED.value
