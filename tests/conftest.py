"""Shared pytest configuration, synthetic fixtures, and isolation hooks (F1.3 & T1.1)."""

from __future__ import annotations

import csv
import logging
import os
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from agentic_automl.config.logging import LOGGER_NAMESPACE
from agentic_automl.config.workspace import ManagedWorkspace
from agentic_automl.contracts import (
    BudgetReference,
    ConfigReference,
    DatasetReference,
    PrivacyDecisionReference,
    PrivacyDecisionStatus,
    RunContext,
    RunContextSnapshot,
)

DEFAULT_TEST_SEED = 42


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register opt-in test flags without changing default deterministic offline runs."""
    parser.addoption(
        "--run-ollama",
        action="store_true",
        default=False,
        help="Run live local Ollama integration tests marked with @pytest.mark.ollama.",
    )
    parser.addoption(
        "--run-docker",
        action="store_true",
        default=False,
        help="Run live local Docker sandbox tests marked with @pytest.mark.docker.",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip @pytest.mark.ollama and @pytest.mark.docker unless their flags are supplied."""
    run_ollama = config.getoption("--run-ollama")
    run_docker = config.getoption("--run-docker")
    skip_ollama = pytest.mark.skip(
        reason="Requires live local Ollama service (pass --run-ollama to run)."
    )
    skip_docker = pytest.mark.skip(
        reason="Requires live local Docker daemon (pass --run-docker to run)."
    )
    for item in items:
        if not run_ollama and "ollama" in item.keywords:
            item.add_marker(skip_ollama)
        if not run_docker and "docker" in item.keywords:
            item.add_marker(skip_docker)


@pytest.fixture(autouse=True)
def isolated_automl_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """Clear AGENTIC_AUTOML_* env vars and isolate workspace_root per test."""
    for key in list(os.environ):
        if key.upper().startswith("AGENTIC_AUTOML_") or key.upper().startswith("F1TEST_"):
            monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv("AGENTIC_AUTOML_ENVIRONMENT", "testing")
    test_workspace = tmp_path / "test_workspace"
    monkeypatch.setenv("AGENTIC_AUTOML_WORKSPACE_ROOT", str(test_workspace))

    yield test_workspace

    # Close any managed logging handlers so Windows file locks do not block tmp_path cleanup.
    for name in list(logging.Logger.manager.loggerDict):
        if name == LOGGER_NAMESPACE or name.startswith(f"{LOGGER_NAMESPACE}."):
            logger_obj = logging.getLogger(name)
            for handler in list(logger_obj.handlers):
                logger_obj.removeHandler(handler)
                handler.close()


@pytest.fixture
def isolated_workspace(tmp_path: Path) -> ManagedWorkspace:
    """Return an isolated ManagedWorkspace rooted under pytest's tmp_path."""
    ws = ManagedWorkspace(tmp_path / "ws")
    ws.ensure_root()
    return ws


@pytest.fixture
def deterministic_seed() -> int:
    """Fixed deterministic seed shared across T1 unit/component tests."""
    return DEFAULT_TEST_SEED


@pytest.fixture
def synthetic_classification_csv(tmp_path: Path) -> Path:
    """Create a deterministic 20-row synthetic binary classification CSV (zero real PII)."""
    csv_path = tmp_path / "synthetic_classification.csv"
    plans = ("basic", "plus", "pro")
    regions = ("north", "south", "east", "west")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["tenure_months", "monthly_spend", "plan_tier", "region", "churn"])
        for idx in range(20):
            tenure = (idx * 3 + 1) % 36 + 1
            spend = round(25.0 + (idx % 5) * 14.5 + (idx // 4) * 3.2, 2)
            plan = plans[idx % len(plans)]
            region = regions[idx % len(regions)]
            churn = 1 if (tenure < 12 and spend > 50.0) or idx % 6 == 0 else 0
            writer.writerow([tenure, spend, plan, region, churn])
    return csv_path


@pytest.fixture
def synthetic_regression_csv(tmp_path: Path) -> Path:
    """Create a deterministic 20-row synthetic tabular regression CSV."""
    csv_path = tmp_path / "synthetic_regression.csv"
    materials = ("brick", "wood", "stone")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["area_sqm", "rooms", "building_age", "material", "price"])
        for idx in range(20):
            area = 55.0 + idx * 7.5
            rooms = 2 + (idx % 4)
            age = (idx * 5) % 40
            material = materials[idx % len(materials)]
            price = round(90000.0 + area * 1450.0 + rooms * 12000.0 - age * 650.0, 2)
            writer.writerow([area, rooms, age, material, price])
    return csv_path


@pytest.fixture
def synthetic_pii_csv(tmp_path: Path) -> Path:
    """Create a synthetic CSV with clearly fake @example.test emails and 555-01xx phones."""
    csv_path = tmp_path / "synthetic_pii.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["record_idx", "email", "phone", "score", "approved"])
        for idx in range(10):
            email = f"synthetic.user{idx:02d}@example.test"
            phone = f"555-01{idx:02d}"
            score = round(0.4 + (idx % 5) * 0.12, 2)
            approved = 1 if idx % 2 == 0 else 0
            writer.writerow([idx + 1, email, phone, score, approved])
    return csv_path


@pytest.fixture
def approved_privacy_decision() -> PrivacyDecisionReference:
    """Return a valid D4-approved PrivacyDecisionReference fixture."""
    return PrivacyDecisionReference(
        decision_id="priv_fixture_001",
        status=PrivacyDecisionStatus.REDACTED_APPROVED,
        policy_version="d4-1.0",
        dataset_version="v1",
        decided_at=datetime(2026, 12, 30, 8, 0, 0, tzinfo=UTC),
        sanitized_context_ref="sanitized/fixture_v1.json",
    )


@pytest.fixture
def sample_run_context(
    deterministic_seed: int,
    approved_privacy_decision: PrivacyDecisionReference,
) -> RunContext:
    """Return a valid immutable RunContext fixture using synthetic references."""
    return RunContext(
        run_id="run_fixture_001",
        correlation_id="corr_fixture_001",
        request_id="req_fixture_001",
        task_id="task_fixture_001",
        objective_reference="Predict binary churn on synthetic dataset",
        task_type="binary_classification",
        dataset_reference=DatasetReference(
            dataset_id="ds_synthetic_churn",
            dataset_version="v1",
            fingerprint_sha256="a" * 64,
            row_count=20,
            column_count=5,
        ),
        config_reference=ConfigReference(
            config_version="1.0",
            config_hash="cfg_fixture_001",
            environment="testing",
        ),
        random_seed=deterministic_seed,
        budget_reference=BudgetReference(
            budget_id="budget_fixture_001",
            timeout_seconds=120.0,
            max_candidates=3,
            max_trials=10,
        ),
        privacy_decision=approved_privacy_decision,
        workflow_stage="initialized",
    )


@pytest.fixture
def sample_run_snapshot(sample_run_context: RunContext) -> RunContextSnapshot:
    """Return an initial immutable RunContextSnapshot fixture."""
    return RunContextSnapshot(
        snapshot_id="snap_000",
        sequence_number=0,
        parent_snapshot_id=None,
        context=sample_run_context,
    )
