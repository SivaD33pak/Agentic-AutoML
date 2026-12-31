"""Tests for F1.1 — Modular Python repository structure and hygiene (XIV-5)."""

from __future__ import annotations

from pathlib import Path

import agentic_automl

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_package_imports_from_src_layout() -> None:
    package_path = Path(agentic_automl.__file__).resolve()
    expected_prefix = (REPO_ROOT / "src" / "agentic_automl").resolve()
    assert package_path.is_relative_to(expected_prefix)
    assert agentic_automl.__version__ == "0.1.0"


def test_required_repository_files_exist() -> None:
    for filename in ("pyproject.toml", "uv.lock", ".gitignore", ".env.example", "README.md"):
        assert (REPO_ROOT / filename).is_file(), f"Missing required repository file: {filename}"


def test_no_unrequested_empty_domain_placeholder_packages() -> None:
    src_pkg = REPO_ROOT / "src" / "agentic_automl"
    children = {p.name for p in src_pkg.iterdir() if p.is_dir() and p.name != "__pycache__"}
    assert children == {
        "config",
        "contracts",
        "llm",
        "storage",
        "data",
        "privacy",
        "pipelines",
        "sandbox",
        "training",
        "hpo",
        "evaluation",
        "reporting",
        "agents",
        "memory",
        "artifacts",
        "ui",
    }
    for child in children:
        pkg_dir = src_pkg / child
        impl_files = [
            f
            for f in pkg_dir.iterdir()
            if f.is_file() and f.suffix == ".py" and f.name != "__init__.py"
        ]
        assert impl_files, f"Domain package '{child}' must not be an empty placeholder"


def test_gitignore_excludes_sensitive_and_runtime_paths() -> None:
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    entries = {line.strip() for line in gitignore if line.strip() and not line.startswith("#")}
    expected = {
        ".env",
        "!.env.example",
        ".venv/",
        "workspace/",
        "datasets/",
        "artifacts/",
        "experiments/",
        "logs/",
        "temp/",
    }
    assert expected.issubset(entries)


def test_env_example_has_safe_values_and_no_real_secrets() -> None:
    content = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "AGENTIC_AUTOML_ENVIRONMENT=development" in content
    assert "AGENTIC_AUTOML_WORKSPACE_ROOT=./workspace" in content
    lowered = content.lower()
    for forbidden in ("sk-", "ghp_", "lin_api_", "password=", "api_key="):
        assert forbidden not in lowered
