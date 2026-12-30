# Agentic AutoML — Lightweight Agentic AutoML Framework

A lightweight, local-first, CPU-capable multi-agent AutoML framework for tabular CSV classification and regression.

- **Repository:** `https://github.com/SivaD33pak/Agentic-AutoML.git`
- **Architecture:** Local-first modular monolith (`src/agentic_automl/`)

## MVP Scope

- **Supported tasks:** Tabular CSV classification and regression.
- **Execution model:** Local-first modular monolith (`src/agentic_automl/`), CPU-first operation, free/open-source tooling.
- **Current foundation status:** Section 02 / **F1 (Project Structure & Configuration)** and **F3 (Shared Contracts & Execution Context)** are implemented; higher-level LLM, ML, agentic, privacy, and UI domains are introduced incrementally.

## Repository Structure

```text
.
├── src/
│   └── agentic_automl/
│       ├── config/            # F1 — Shared config, workspace, logging & bootstrap
│       └── contracts/         # F3 — Shared Pydantic contracts, IDs, RunContext, envelopes
├── tests/
│   ├── fixtures/              # Synthetic / anonymized test fixtures (policy only until needed)
│   ├── unit/                  # Isolated unit & component tests
│   └── integration/           # End-to-end & CLI integration tests
├── pyproject.toml
├── uv.lock
├── .env.example
└── .gitignore
```

---

## Prerequisites

- **Python:** `3.11`, `3.12`, or `3.13` (`>=3.11,<3.14`)
- **uv:** Dependency and virtual-environment manager

Install `uv` if it is not already on your `PATH`:

```powershell
python -m pip install --user uv
python -m uv --version
```

> **Windows tip:** If `uv` is not found directly in PowerShell after `pip install --user uv`, invoke it via `python -m uv ...` or add your Python user `Scripts` directory (e.g. `%APPDATA%\Python\Python313\Scripts`) to `PATH`.

---

## Clean Setup & Environment Sync

Clone/open the repository root and synchronize the locked environment from `pyproject.toml` and `uv.lock`:

```powershell
python -m uv sync --locked
```

This creates `.venv/` and installs runtime and development dependencies (`pydantic`, `pydantic-settings`, `pytest`, `ruff`) reproducibly without paid external services.

---

## Configuration & Precedence

F1 uses **Pydantic Settings** (`agentic_automl.config`) with the following strict precedence (highest to lowest):

1. **Operating-system environment variables**
2. **Local `.env` file** (in `development` mode, or when explicitly passed)
3. **Application defaults**

Copy `.env.example` to `.env` for local development (never commit `.env` or real credentials):

```powershell
Copy-Item .env.example .env
```

### Shared Application Settings (`AGENTIC_AUTOML_*`)

| Variable | Default | Description |
|---|---|---|
| `AGENTIC_AUTOML_ENVIRONMENT` | `development` | `development` or `testing` |
| `AGENTIC_AUTOML_WORKSPACE_ROOT` | `./workspace` | Root directory for managed local workspace |
| `AGENTIC_AUTOML_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` |
| `AGENTIC_AUTOML_LOG_FORMAT` | `text` | `text` or `json` |
| `AGENTIC_AUTOML_LOG_TO_FILE` | `false` | Write logs under `<workspace_root>/logs/` |
| `AGENTIC_AUTOML_LOG_FILE_NAME` | `application.log` | Single safe filename inside `logs/` |
| `AGENTIC_AUTOML_RANDOM_SEED` | `42` | Non-negative integer seed convention |

### Domain-Owned Settings Composition

Domains define their own `DomainSettingsBase` subclasses and compose them through `SettingsRegistry` or `load_composed_settings(...)`:

```python
from pydantic_settings import SettingsConfigDict
from agentic_automl.config import DomainSettingsBase, SettingsRegistry, bootstrap_application


class MyDomainSettings(DomainSettingsBase):
    model_config = SettingsConfigDict(env_prefix="AGENTIC_AUTOML_MYDOMAIN_")
    max_items: int = 10


registry = SettingsRegistry()
registry.register("mydomain", MyDomainSettings)
ctx = bootstrap_application(domain_models=registry.models)
```

---

## Managed Workspace & Dev/Test Isolation

`ManagedWorkspace` resolves paths under the configured `workspace_root` and organizes logical areas incrementally (`datasets/`, `artifacts/`, `experiments/`, `logs/`, `temp/`) without pre-creating unused directories.

- **Development mode** uses the configured development workspace (default `./workspace`) and reads local `.env` if present.
- **Testing mode** (`AGENTIC_AUTOML_ENVIRONMENT=testing` or `create_test_settings(tmp_path)`):
  - Ignores local `.env` by default.
  - Rejects pointing `workspace_root` at the default development `./workspace` directory.
  - Isolates temporary files and test logs under pytest `tmp_path`.

> **Boundary note:** F1 path helpers prevent unintended path traversal inside managed directories, but F1 is not a security sandbox. Sandboxed execution enforcement belongs to `P4`.

---

## Shared Contracts (`F3`)

`agentic_automl.contracts` provides lightweight, versioned Pydantic contracts (`schema_version = "1.0"`) for cross-domain exchange without introducing a shared mutable context, central ID service, event bus, or persistence layer:

- **Composition over inheritance:** Domain schemas compose `ContractMetadata`, typed identifiers (`RunId`, `TaskId`, `PlanId`, `CandidateId`, `ExperimentId`, `ArtifactId`, `RequestId`, `CorrelationId`, `SnapshotId`), `ErrorInfo`, `RunEvent`, and `ArtifactReference` while retaining full ownership of their detailed schemas.
- **Identifier ownership:** F3 validates format/safety invariants at boundaries; owning components generate IDs (`A1` for run/task/snapshot/request/correlation, `A2` for plan, `E1` for experiment, `S3` for artifact).
- **Immutable `RunContextSnapshot` progression:** `RunContext` and `RunContextSnapshot` freeze nested metadata (`MappingProxyType` + `tuple`) and reject raw dataset rows, secrets, or unrestricted paths. `A1` advances context using `derive_next_snapshot(...)` and verifies chains with `verify_snapshot_lineage(...)`.
- **JSON boundary validation:** `serialize_contract_json(...)` and `deserialize_contract_json(...)` enforce UTC-aware timestamps and explicitly reject unsupported schema versions (`UnsupportedContractVersionError`).

---

## Startup Check, Testing & Linting

Run the isolated foundational startup check:

```powershell
$tmp = Join-Path $env:TEMP ("automl_check_" + [guid]::NewGuid().ToString("N"))
$env:AGENTIC_AUTOML_ENVIRONMENT = "testing"
$env:AGENTIC_AUTOML_WORKSPACE_ROOT = $tmp
python -m uv run agentic-automl --check
Remove-Item -Recurse -Force $tmp
```

Run the automated test suite and linter:

```powershell
python -m uv run pytest -v
python -m uv run ruff check src tests
```

---

## Troubleshooting

- **`uv : The term 'uv' is not recognized`**: Run `python -m uv ...` or add Python's user `Scripts` directory to `PATH`.
- **`Testing environment cannot use the default development workspace`**: In `testing` mode, always set `AGENTIC_AUTOML_WORKSPACE_ROOT` to an isolated temporary directory (or use `create_test_settings(tmp_path)`).
- **`Invalid application configuration`**: Check the reported field name and constraints (for example, `log_level` must be a valid Python log level and `log_file_name` must not contain path separators or `..`).
- **Clean re-sync fails (`uv sync --locked`)**: Ensure `pyproject.toml` and `uv.lock` are in sync; run `python -m uv lock` only when intentionally updating dependencies.
