"""Tests for T1.1 — Pytest foundation, synthetic fixtures, markers, and coverage (XIV-149)."""

from __future__ import annotations

import csv
import tomllib
from pathlib import Path

import pytest

from agentic_automl.contracts import PrivacyDecisionStatus, RunContext, RunContextSnapshot

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.unit
def test_pyproject_defines_pytest_markers_and_coverage_config() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    pytest_cfg = pyproject["tool"]["pytest"]["ini_options"]
    assert "--strict-markers" in pytest_cfg["addopts"]
    marker_names = {entry.split(":", 1)[0].strip() for entry in pytest_cfg["markers"]}
    assert {"unit", "integration", "ollama", "slow"}.issubset(marker_names)

    cov_run = pyproject["tool"]["coverage"]["run"]
    assert cov_run["source"] == ["agentic_automl"]
    assert cov_run["branch"] is True

    cov_report = pyproject["tool"]["coverage"]["report"]
    assert cov_report["show_missing"] is True
    assert cov_report["exclude_also"]


@pytest.mark.unit
def test_synthetic_classification_and_regression_fixtures_are_deterministic(
    synthetic_classification_csv: Path,
    synthetic_regression_csv: Path,
    deterministic_seed: int,
) -> None:
    assert deterministic_seed == 42
    with synthetic_classification_csv.open("r", encoding="utf-8", newline="") as handle:
        clf_rows = list(csv.DictReader(handle))
    assert len(clf_rows) == 20
    assert {"tenure_months", "monthly_spend", "plan_tier", "region", "churn"} == set(
        clf_rows[0].keys()
    )
    assert all(row["churn"] in {"0", "1"} for row in clf_rows)

    with synthetic_regression_csv.open("r", encoding="utf-8", newline="") as handle:
        reg_rows = list(csv.DictReader(handle))
    assert len(reg_rows) == 20
    assert {"area_sqm", "rooms", "building_age", "material", "price"} == set(reg_rows[0].keys())
    assert all(float(row["price"]) > 0 for row in reg_rows)


@pytest.mark.unit
def test_synthetic_pii_fixture_uses_reserved_non_routable_values(
    synthetic_pii_csv: Path,
) -> None:
    with synthetic_pii_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 10
    assert all(row["email"].endswith("@example.test") for row in rows)
    assert all(row["phone"].startswith("555-01") for row in rows)


@pytest.mark.unit
def test_shared_f3_context_fixtures_are_immutable_and_approved(
    sample_run_context: RunContext,
    sample_run_snapshot: RunContextSnapshot,
) -> None:
    assert sample_run_context.random_seed == 42
    assert sample_run_context.privacy_decision is not None
    assert sample_run_context.privacy_decision.status == PrivacyDecisionStatus.REDACTED_APPROVED
    assert sample_run_snapshot.sequence_number == 0
    assert sample_run_snapshot.context == sample_run_context
