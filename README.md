# Agentic AutoML — Lightweight Agentic AutoML Framework

A lightweight, local-first, CPU-capable multi-agent AutoML framework for tabular CSV classification and regression.

- **Repository:** `https://github.com/SivaD33pak/Agentic-AutoML.git`
- **Architecture:** Local-first modular monolith (`src/agentic_automl/`)

## MVP Scope

- **Supported tasks:** Tabular CSV classification and regression.
- **Execution model:** Local-first modular monolith (`src/agentic_automl/`), CPU-first operation, free/open-source tooling.
- **Current foundation status:** All 8 waves are complete (`F1–F3`, `ST1.1–ST1.4`, `D1–D4`, `P1–P4`, `M1–M5`, `A1–A4`, `E1–E3`, `S1–S3`, and Section 09 `T1–T4` unit/integration/benchmark/ablation/resource verification).

## Repository Structure

```text
.
├── src/
│   └── agentic_automl/
│       ├── config/            # F1 — Shared config, workspace, logging & bootstrap
│       ├── contracts/         # F3 — Shared Pydantic contracts, IDs, RunContext, envelopes
│       ├── llm/               # F2 — Local Ollama runtime, readiness, structured outputs, D4 gate
│       ├── storage/           # ST1.1 — Shared safe path, atomic write, hashing & cleanup primitives
│       ├── data/              # D1–D3 — CSV intake, versioning, profiling, task/complexity analysis
│       ├── privacy/           # D4 — PII detection, protected mappings, local-only LLM gate
│       ├── pipelines/         # P1–P3 — Curated component registry, preprocessing & sklearn assembly
│       ├── sandbox/           # P4 — Independent artifact validator, policy & Docker sandbox
│       ├── training/          # M1 — Leakage-safe splits, fixed Option A worker, metrics & diagnostics
│       ├── hpo/               # M2 — Bounded Optuna search spaces, TPE/random sampler & trial tracking
│       ├── evaluation/        # M3–M4 — Candidate comparison/selection, robustness, calibration & SHAP
│       ├── reporting/         # M5 — Provenance-verified 10-section HTML & JSON experiment reports
│       ├── agents/            # A1–A4 — Orchestrator, planner, adaptive selector & feedback revision
│       ├── memory/            # E1–E3 — SQLite experiment history, case retrieval & experience planning
│       ├── artifacts/         # S3 — Finalized fitted pipeline packaging, manifest & trusted verification
│       └── ui/                # S1–S2 — Local Streamlit workspace, run controls & results dashboard
├── benchmarks/
│   ├── protocol.py            # T3.1 — Curated 8-dataset tabular benchmark suite & SplitManager alignment
│   ├── baselines.py           # T3.2 — Dummy, Fixed sklearn RF, and FLAML CPU comparators
│   ├── runner.py              # T3.3 — Comparable T3 benchmark execution harness
│   ├── analysis.py            # T3.4 — Summary tables, wins/losses, mean ranks & markdown report
│   ├── ablations.py           # T4.1–T4.3 — Reference & 5 one-mechanism-at-a-time ablations + probes
│   ├── profiling.py           # T4.4 — 3-tier budget sensitivity & CPU/RAM/LLM resource profiling
│   └── results/               # Retained empirical T3 & T4 raw JSON, summaries & markdown reports
├── docker/
│   └── sandbox.Dockerfile     # Prebuilt non-root runtime image for Option A sandbox execution
├── tests/
│   ├── fixtures/              # Synthetic / anonymized test fixtures & coverage policy
│   ├── unit/                  # T1 — Isolated unit & component tests (offline, mocked LLM)
│   └── integration/           # T2 — Cross-component & opt-in live Ollama tests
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

This creates `.venv/` and installs runtime and development dependencies (`pydantic`, `pydantic-settings`, `numpy`, `pandas`, `scikit-learn`, `optuna`, `shap`, `pytest`, `pytest-cov`, `ruff`) reproducibly without paid external services.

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

## Local LLM Runtime (`F2`)

`agentic_automl.llm` provides the application-level `LLMProvider` abstraction and the sole MVP provider adapter (`OllamaProvider`), communicating over a **loopback-only** local Ollama REST endpoint (`http://127.0.0.1:11434`).

- **Non-blocking startup:** `check_startup_llm_readiness(...)` reports `RuntimeStatus` and `ModelAvailability` as distinct states without blocking non-LLM startup or auto-pulling missing models.
- **Initial model candidate:** `qwen2.5:3b` is configured as the initial candidate pending hardware, structured-output reliability, and speed benchmarking on your local machine—not a permanent architectural lock-in.
- **Privacy & bounds:** Dataset-derived requests lacking `D4` approval (`APPROVED` or `REDACTED_APPROVED`) are rejected before inference (`F2.PRIVACY_GATE_REJECTED`); oversized contexts are rejected without truncation; default concurrency is `1` with bounded queueing and at most `1` transient retry.

### LLM Configuration (`AGENTIC_AUTOML_LLM_*`)

| Variable | Default | Description |
|---|---|---|
| `AGENTIC_AUTOML_LLM_PROVIDER` | `ollama` | Sole MVP provider |
| `AGENTIC_AUTOML_LLM_ENDPOINT` | `http://127.0.0.1:11434` | Loopback-only Ollama URL (`127.0.0.1`, `localhost`, `::1`) |
| `AGENTIC_AUTOML_LLM_MODEL_NAME` | `qwen2.5:3b` | Configured Ollama model tag (candidate pending benchmark) |
| `AGENTIC_AUTOML_LLM_CONNECT_TIMEOUT_SECONDS` | `3.0` | Connection/probe timeout |
| `AGENTIC_AUTOML_LLM_INFERENCE_TIMEOUT_SECONDS` | `60.0` | Per-call inference timeout ceiling |
| `AGENTIC_AUTOML_LLM_MAX_RETRIES` | `1` | Max transient provider retries (`0` or `1`) |
| `AGENTIC_AUTOML_LLM_MAX_CONCURRENT_REQUESTS` | `1` | Active local inference slots |
| `AGENTIC_AUTOML_LLM_MAX_QUEUE_SIZE` | `4` | Bounded queue capacity before capacity rejection |
| `AGENTIC_AUTOML_LLM_CONTEXT_WINDOW_TOKENS` | `8192` | Context budget; oversized prompts fail without truncation |

---

## Shared Storage Primitives (`ST1.1`)

`agentic_automl.storage` provides reusable, low-level local filesystem and integrity helpers consumed by domain-owned adapters (`D1` datasets, `D4` privacy mappings, `E1` history, `P4` temporary workspaces, `S3` artifacts) without taking over domain policies, leases, or lifecycle decisions:

- **Workspace-confined paths & directory creation:** `resolve_safe_path`, `validate_managed_path`, `ensure_directory`, and `to_logical_locator` build on `ManagedWorkspace` and reject path traversal, symlinks, and directory junctions.
- **Streaming SHA-256 & integrity verification:** `sha256_bytes`, `sha256_stream`, `compute_file_sha256`, and `verify_file_integrity` hash in bounded chunks and compare digests in constant time.
- **Atomic single-file writes & recovery:** `atomic_write_stream`, `atomic_write_bytes`, `atomic_write_text`, `atomic_copy_file`, and `cleanup_interrupted_temp_files` stage writes in `.st1_tmp_*.tmp` sibling files, flush/`fsync`, verify read-back integrity, and promote via `os.replace`.
- **Bounded retries & safe cleanup:** `run_with_bounded_retry`, `safe_delete_file`, and `safe_delete_directory` classify OS failures into structured `StorageOutcome` / F3 `ErrorInfo` results without false completion.

### Platform & Security Limitations (Windows & Linux)

- **Single-file atomicity only:** `os.replace` updates one file path atomically; it is **not** a transaction across multiple files, SQLite metadata, or domain boundaries.
- **Durability differences:** On POSIX, ST1 attempts file `os.fsync` and parent-directory `fsync` where supported by the filesystem. On Windows, Python does not support parent-directory `fsync`, and transient file locks (such as antivirus scanners or open handles) may temporarily block `os.replace` or `unlink` until bounded retries succeed or exhaust.
- **Permissions are not encryption:** Owner-only permissions (`0o700`/`0o600` on POSIX; user-account NTFS ACLs on Windows) restrict casual local access but do not encrypt data at rest or protect against privileged host users or a compromised host.
- **Not a sandbox or encryption layer:** SHA-256 verifies integrity only, and ST1 path helpers are not an execution sandbox (`P4` owns sandboxing).

---

## Dataset Intake & Lifecycle (`D1`)

`agentic_automl.data` (`D1`) handles deterministic CSV dataset intake, structural validation, and lifecycle coordination:

- **Configurable limits (`DataIntakeSettings`):** Composes with F1 `SettingsRegistry` (`AGENTIC_AUTOML_DATA_*`) to enforce file size, row count, column count, and supported `.csv` extensions before expensive processing.
- **Ambiguity-only CSV parsing:** Automatically detects encoding, delimiter, and header presence; requests user confirmation only when uncertain and assigns temporary `col_0..` names for headerless files without consuming row 0.
- **Content-identity versioning:** Uses SHA-256 content hashes (independent of filename) to offer reuse on identical bytes and `new_version` vs `create_separate` on colliding dataset names.
- **Request normalization:** Preserves verbatim `objective_original`, enforces user-confirmed targets for supervised classification/regression, and maps into F3 `DatasetReference` / `BudgetReference` contracts.
- **Lease & deletion coordination:** Persists exact-version access leases (`AVAILABLE -> DELETION_PENDING -> DELETING -> DELETED`) and a durable deletion journal reconciling `RunLifecycleProvider` (`A1`), `MappingDeletionHandler` (`D4`), and `HistoryAvailabilityHandler` (`E1`).

---

## Dataset Profiling, Task Analysis & Privacy (`D2`, `D3`, `D4`)

- **D2 Dataset Profiling (`agentic_automl.data.profiling`):** Deterministic, read-only profiling using `pandas`/`NumPy` without mutating source CSVs (`Exact` / `Estimated` / `Unavailable` / `Incomplete` accuracy labels, hybrid bounded sampling, IQR outliers, target profiling, and non-proof leakage warnings).
- **D3 Task Understanding & Complexity (`agentic_automl.data.task_analysis`):** Deterministic-first classification/regression interpretation, target suitability checks, explainable `Low`/`Medium`/`High` complexity classification distinct from planning uncertainty, and a strict `BLOCKED` gate requiring user correction/reassessment before downstream planning (`require_planning_ready(...)`).
- **D4 Privacy Control & Sanitization (`agentic_automl.privacy`):** Deterministic PII/sensitive-field detection, three-level classification with auditable user overrides, metadata-first sanitization (aliasing, suppression, substitution, aggregation, generalization, exclusion) with local-only protected alias mappings (`ProtectedMappingStore` + D1 deletion integration), local-only MVP destination policy (all external destinations blocked, zero silent fallback), fail-closed validation, safe audit logs, and `D4F2InferenceGate` integration with `F2`.

---

## Dynamic Pipelines & Controlled Sandbox (`P1–P4`)

- **P1 Pipeline Specification & Component Registry (`agentic_automl.pipelines`):** Versioned sequential tabular specification (`PipelineSpecification`, `spec_version = "1.0"`) backed by a curated allowlist of 28 built-in components (`registry_version = "p1-1.0"`): numerical/categorical imputers, scalers, one-hot/ordinal encoders, `VarianceThreshold`/`SelectKBest` selectors, and 16 classification/regression estimators. Rejects arbitrary Python, dynamic installs, general DAGs, and dynamically composed Voting/Stacking ensembles.
- **P2 Dynamic Preprocessing (`agentic_automl.pipelines.preprocessing`):** Consumes D2 schema/column metadata and validated P1 specs to build unfitted `ColumnTransformer` branches and optional post-transform feature selection; rejects unmapped or type-incompatible columns without silent drops.
- **P3 Model Pipeline Assembly (`agentic_automl.pipelines.assembly`):** Composes unfitted P2 preprocessing (or `"passthrough"` when disabled) with a fresh P1 estimator instance in a standard `sklearn.pipeline.Pipeline` with canonical provenance hashes.
- **P4 Validation & Docker Sandbox (`agentic_automl.sandbox`):** Independently validates assembled artifacts, enforces fail-closed security and detectable ML execution-integrity policies, and runs the fixed Option A worker (`python -m agentic_automl.sandbox.worker_entry`) inside a prebuilt Docker container (`docker/sandbox.Dockerfile`) with `--network=none`, non-root user (`10001:10001`), `--read-only` rootfs, `--cap-drop=ALL`, `--security-opt=no-new-privileges:true`, least-privilege mounts, bounded sanitized logs, and explicit CPU/memory/disk/PIDs/wall-clock limits.

### Docker Sandbox Setup & Explicit Limitations

Build the prebuilt Option A sandbox image locally (requires Docker Desktop / Docker Engine running):

```powershell
docker build -f docker/sandbox.Dockerfile -t agentic-automl-sandbox:latest .
python -m uv run pytest --run-docker -m docker -v
```

> **Docker Isolation Limitations:** Docker containers share the host OS kernel and serve as a practical local process, filesystem, network, and resource containment layer for structured P1–P3 pipeline artifacts. Docker is **not** an absolute security boundary or certification for hostile multi-tenant workloads.

---

## Model Training, Optuna HPO, Selection, Reliability & Reporting (`M1–M5`)

- **M1 Model Training & Validation (`agentic_automl.training`):** Deterministic `SplitManager` (`Holdout` / `StratifiedHoldout` / `KFold` / `StratifiedKFold` configurable via `AGENTIC_AUTOML_TRAINING_*`), schema-driven baseline specs (`clf_logistic_regression` / `reg_ridge`), `EvaluationService` preserving `MetricIdentity` and distinguishing poor predictive performance from execution failures, and Option A in-sandbox execution (`TrainingController` -> `P4 SandboxManager` -> `worker_entry --mode m1_train`) with zero unsandboxed fallback. Untouched final-test access requires a signed M3 `FinalTestAuthorizationToken`.
- **M2 Hyperparameter Optimization (`agentic_automl.hpo`):** `SearchSpaceManager` deriving bounded spaces from `P1` tunable metadata, `OptunaStudyManager` (`TPE` default + `RandomSampler` fallback + optional fold-level `MedianPruner`), and sequential `OptimizationController` enforcing trial/time budgets, invalid-config deduplication, and final-test exclusion.
- **M3 Experiment Comparison & Selection (`agentic_automl.evaluation.selection`):** Primary-metric-first ranking with protocol-compatibility checks, documented tie-breakers, optional pre-selection M4 reliability policy, locked `SelectionRecord`, and sole M3->M1 final-test authorization.
- **M4 Reliability & Explainability (`agentic_automl.evaluation.reliability`):** Two-stage assessment (policy-triggered pre-selection diagnostics on dev/val data; descriptive post-selection explanations that never reopen selection) covering copy-only missing-value/noise perturbations (`RobustnessTester`), bootstrap/repeatability stability (`StabilityAnalyzer`), reliability curves/Brier/ECE (`CalibrationAnalyzer`), per-class imbalance (`ClassDiagnosticsAnalyzer`), and bounded privacy-sanitized global/local SHAP (`ShapExplanationEngine`).
- **M5 Results & Report Generation (`agentic_automl.reporting`):** Authoritative cross-domain `ResultCollector`, `EvidenceValidator` & `ReportConsistencyChecker`, deterministic 10-section `ExperimentReport` rendered to XSS-escaped HTML5 + F3 JSON (`ReportController`), and optional D4-sanitized `GroundedNarrativeGenerator`.

---

## Agentic Orchestration & Adaptive Planning (`A1–A4`)

- **A1 Orchestration & Workflow Control (`agentic_automl.agents.orchestrator`, `state_service`, `registry`, `control`):** Hybrid capability registry, dependency-aware bounded-concurrency dispatcher, authoritative `RunState`/`CandidateState` state machines with F3 `RunContextSnapshot` progression, cooperative cancellation preserving valid completed results, outermost run deadlines, bounded transient retries, and global budget governance.
- **A2 Dataset-Grounded Plan Generation (`agentic_automl.agents.planner`, `plan_schemas`, `plan_validation`):** Assembles D1–D4 + P1 context, invokes `F2` local Ollama strictly via D4-sanitized context (or deterministic fallback), validates against P1 compatibility/constraints, and applies bounded structured correction before A3 handoff.
- **A3 Adaptive Candidate Selection (`agentic_automl.agents.adaptive_selector`):** Option A pre-generation allowance proposed for A1 authorization, structural/semantic diversity & redundancy removal (preserving meaningful same-family alternatives), lightweight deterministic prioritization, `equal_then_adjust` allocation, and at most one A1-authorized top-up.
- **A4 Feedback-Driven Revision (`agentic_automl.agents.revision`):** Outcome intake & failure taxonomy (`ExperimentOutcomeInput`, `OutcomeDiagnoser`), repeated-failure equivalence detection, `RETAIN`/`REFINE`/`REPLACE`/`STOP` policy, and A1-authorized two-path routing (Path A targeted adjustment vs Path B new strategy via A2/A3), both passing through mandatory `P4` validation/execution.

---

## Experiment Memory & Lifecycle Recovery (`E1–E3`, `ST1.2–ST1.4`)

- **ST1.2–ST1.4 Lease, Journal & Deletion Consistency (`agentic_automl.storage.recovery`, `data.repository`, `agents.state_service`, `sandbox.runtime`, `privacy.mappings`):** Low-level JSON state recovery (`load_json_state`/`save_json_state`) and OS process probes (`check_process_alive`) backing D1-owned heartbeat leases, A1 restart liveness reconciliation (`WorkflowStateService.get_run_liveness`), P4 execution termination (`P4ExecutionTerminator`), and durable version/dataset deletion journals requiring confirmed original data deletion, exact-version `D4` mapping cleanup (`confirmed`/`pending`/`failed`), and `E1` unavailability updates before reporting `DELETED`.
- **E1 Experiment Storage & History (`agentic_automl.memory.repository`, `migrations`, `schemas`):** Local SQLite relational store (`experiments.sqlite3`) with versioned forward migrations, transactional multi-write rollback, integrity/foreign-key checks, idempotent event ingestion, privacy-safe contextual metrics (strictly separating `training`/`validation`/`cross_validation`/`final_test`), controlled F3/S3 artifact references, and ST1.4 `mark_versions_unavailable` preserving historical records.
- **E2 Experience Retrieval & Knowledge Extraction (`agentic_automl.memory.retrieval`):** Structured compatibility matching across task, dataset scale/features/quality, evaluation protocol, resource fit, and evidence completeness; deterministic bounded ranking across successful, failed, partial, and inconclusive cases; separation of `OBSERVED_RESULT`, `RECURRING_PATTERN`, and `POSSIBLE_EXPLANATION`; and D4 private/shared access enforcement excluding `FINAL_TEST` evidence.
- **E3 Experience-Aware Planning (`agentic_automl.memory.experience_planner`):** Multi-dimension applicability assessment (`strong`/`cautious`/`ignore`), bounded `A2` advisory hints, bounded `A3` prioritization deltas (never overriding budgets or feasibility), `A4` historical caution signals, auditable `ExperienceInfluenceRecord` traces, safe non-memory fallbacks, and memory-off ablation toggles (`AGENTIC_AUTOML_MEMORY_E3_ENABLE_EXPERIENCE_PLANNING` / `disable_memory_influence`).

---

## Startup Check, Testing & Coverage (`T1.1`)

Run the isolated foundational startup check:

```powershell
$tmp = Join-Path $env:TEMP ("automl_check_" + [guid]::NewGuid().ToString("N"))
$env:AGENTIC_AUTOML_ENVIRONMENT = "testing"
$env:AGENTIC_AUTOML_WORKSPACE_ROOT = $tmp
python -m uv run agentic-automl --check
Remove-Item -Recurse -Force $tmp
```

Run the automated offline test suite, coverage check (80% target), and linter:

```powershell
python -m uv run ruff check src tests
python -m uv run pytest -v -m "not ollama and not docker"
python -m uv run pytest --cov=agentic_automl --cov-report=term-missing --cov-fail-under=80 -m "not ollama and not docker"
```

Run the live local Ollama integration test (requires Ollama running locally with the configured model pulled, e.g. `ollama pull qwen2.5:3b`):

```powershell
ollama list
python -m uv run pytest --run-ollama -m ollama -v
```

---

## Benchmarks & Ablations (`T3–T4`)

Install the optional `benchmark` dependency group (`flaml[automl]`, `psutil`):

```powershell
python -m uv sync --locked --group benchmark
```

Run the 8-dataset `T3` comparative benchmark (with local Ollama running) and generate the analysis report (`benchmarks/results/t3_benchmark_report.md`):

```powershell
python -m uv run python -m benchmarks.runner --llm-mode ollama --seeds 42,43
python -m uv run python -m benchmarks.analysis
```

Run the `T4` 5-mechanism ablation suite, synthetic validation/privacy probes, and 3-tier budget/resource profiling (`benchmarks/results/t4_ablation_report.md`):

```powershell
python -m uv run python -m benchmarks.ablations --llm-mode ollama --seeds 42,43,44
python -m uv run python -m benchmarks.profiling --llm-mode ollama --seeds 42,43,44
```

---

## Troubleshooting

- **`uv : The term 'uv' is not recognized`**: Run `python -m uv ...` or add Python's user `Scripts` directory to `PATH`.
- **`F2.RUNTIME_UNAVAILABLE` or `F2.MODEL_UNAVAILABLE`**: Start your local Ollama runtime (`ollama serve` / Ollama Desktop) and verify the configured model appears in `ollama list` (pull manually with `ollama pull <model>` if missing; the app never auto-pulls).
- **`Testing environment cannot use the default development workspace`**: In `testing` mode, always set `AGENTIC_AUTOML_WORKSPACE_ROOT` to an isolated temporary directory (or use `create_test_settings(tmp_path)`).
- **`Invalid application configuration`**: Check the reported field name and constraints (for example, `log_level` must be a valid Python log level, `log_file_name` must not contain path separators or `..`, and `AGENTIC_AUTOML_LLM_ENDPOINT` must use a loopback host).
- **Clean re-sync fails (`uv sync --locked`)**: Ensure `pyproject.toml` and `uv.lock` are in sync; run `python -m uv lock` only when intentionally updating dependencies.
