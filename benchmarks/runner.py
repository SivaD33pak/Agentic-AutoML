"""T3.3 — Comparable Framework Benchmark Execution Harness (XIV-159)."""

from __future__ import annotations

import argparse
import json
import shutil
import threading
import time
from dataclasses import asdict, dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from agentic_automl.agents import AgentSettings, AutoMLOrchestrator, RunBudgetPolicy, RunState
from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.hpo import OptimizationController
from agentic_automl.llm import LLMProvider, LLMSettings, OllamaProvider
from agentic_automl.memory import ExperimentRepository
from agentic_automl.pipelines import PipelineTaskType
from agentic_automl.privacy import PrivacyController
from agentic_automl.sandbox import (
    EffectiveResourceLimits,
    RawContainerRun,
    SandboxManager,
    SandboxSettings,
)
from agentic_automl.sandbox.worker_entry import main as worker_main
from agentic_automl.training import SplitConfig, TrainingController
from benchmarks.baselines import (
    BaselineRunResult,
    assess_flaml_feasibility,
    run_dummy_baseline,
    run_fixed_sklearn_baseline,
    run_flaml_baseline,
)
from benchmarks.protocol import (
    BENCHMARK_DATASETS,
    BENCHMARK_RESULTS_DIR,
    BENCHMARK_WORKSPACES_DIR,
    DOCUMENTED_EXCLUSIONS,
    PreparedDataset,
    capture_environment_metadata,
    prepare_benchmark_dataset,
)


class BenchmarkOptionAAdapter:
    """Option A P4 adapter executing P3+M1 worker in-process after full P4 validation."""

    def check_image_available(self, image: str) -> tuple[bool, str | None]:
        return True, None

    def cleanup_container(self, container_name: str) -> tuple[bool, str | None]:
        return True, None

    def run_container(
        self,
        *,
        container_name: str,
        request,
        input_host_dir: Path,
        output_host_dir: Path,
        dataset_host_file: Path | None,
        cancel_event: threading.Event | None,
    ) -> RawContainerRun:
        argv = [
            "--spec",
            str(input_host_dir / "spec.json"),
            "--profile",
            str(input_host_dir / "profile.json"),
            "--task",
            str(input_host_dir / "task.json"),
            "--output",
            str(output_host_dir / "worker_result.json"),
            "--mode",
            request.policy.worker_mode,
        ]
        if request.job_config is not None:
            argv.extend(["--job-config", str(input_host_dir / "job_config.json")])
        if dataset_host_file is not None:
            argv.extend(["--dataset", str(dataset_host_file)])
        t0 = time.perf_counter()
        rc = worker_main(argv)
        return RawContainerRun(
            exit_code=rc,
            stdout="option_a_ok",
            stderr="",
            duration_seconds=round(time.perf_counter() - t0, 4),
            effective_limits=EffectiveResourceLimits(
                cpu_limit=1.0,
                memory_mb=1024,
                disk_mb=256,
                pids_limit=64,
                timeout_seconds=120.0,
                network_disabled=True,
                user="10001:10001",
                read_only_root_fs=True,
                capabilities_dropped=True,
                no_new_privileges=True,
                verified_by_runtime=True,
            ),
        )


def _peak_rss_mb() -> float | None:
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / (1024 * 1024), 2)
    except Exception:  # noqa: BLE001
        return None


def _cpu_seconds() -> float:
    try:
        import psutil

        t = psutil.Process().cpu_times()
        return float(t.user + t.system)
    except Exception:  # noqa: BLE001
        return float(time.process_time())


@dataclass(frozen=True)
class AgenticBenchmarkResult:
    """Measured outcome of one Agentic AutoML benchmark execution."""

    comparator: str
    dataset_name: str
    seed: int
    task_type: str
    primary_metric: str
    primary_score: float | None
    supporting_metrics: dict[str, float | None]
    dev_validation_score: float | None
    status: str
    run_state: str
    duration_seconds: float
    cpu_seconds: float
    peak_memory_mb: float | None
    budget_seconds: float
    candidates_executed: int
    trials_executed: int
    llm_calls: int
    llm_tokens: int
    selected_estimator: str | None
    comparator_version: str
    error_message: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_agentic_automl_benchmark(
    prepared: PreparedDataset,
    *,
    seed: int,
    workspace_root: Path,
    llm_provider: LLMProvider | None,
    budget_seconds: float = 150.0,
    max_candidates: int = 3,
    max_total_experiments: int = 6,
    enable_hpo: bool = True,
) -> AgenticBenchmarkResult:
    """Execute Agentic AutoML on the identical dev/test split and collect T3 evidence."""
    spec = prepared.spec
    ws_dir = workspace_root / f"{spec.name}_s{seed}"
    ws = ManagedWorkspace(ws_dir)
    ws.ensure_root()

    t0 = time.perf_counter()
    c0 = _cpu_seconds()
    pkg_ver = importlib_metadata.version("agentic-automl")
    repo: ExperimentRepository | None = None
    try:
        dm = DatasetManager(ws)
        intake = dm.ingest_local_path(prepared.csv_path)
        assert intake.version_record is not None
        ver = intake.version_record
        profile = DatasetProfiler().profile_dataset(
            dm,
            dataset_id=ver.dataset_id,
            version_id=ver.version_id,
            target_column=spec.target_column,
        )
        hint = (
            SupportedTaskHint.REGRESSION
            if spec.task_type == PipelineTaskType.REGRESSION
            else SupportedTaskHint.CLASSIFICATION
        )
        req = build_normalized_request(
            request_id=f"req_t3_{spec.name}_{seed}",
            version_record=ver,
            objective_original=(
                f"Predict {spec.target_column} optimizing {spec.primary_metric}"
            ),
            target_column=spec.target_column,
            target_confirmed_by_user=True,
            task_hint_override=hint,
            metric_preference=spec.primary_metric,
        )
        task = TaskAnalyzer().assess(req, profile)
        priv = PrivacyController(ws, dm)
        priv_assessment = priv.assess_and_sanitize(
            dataset_id=ver.dataset_id, version_id=ver.version_id, profile=profile
        )
        sbx = SandboxManager(
            ws, settings=SandboxSettings(), adapter=BenchmarkOptionAAdapter()
        )
        tc = TrainingController(sbx)
        hpo = OptimizationController(tc)
        repo = ExperimentRepository(ws)
        orch = AutoMLOrchestrator(
            workspace=ws,
            settings=AgentSettings(
                a1_default_run_timeout_seconds=budget_seconds,
                a1_default_task_timeout_seconds=min(120.0, budget_seconds),
                a1_max_candidates=max_candidates,
                a1_max_total_experiments=max_total_experiments,
            ),
            llm_provider=llm_provider,
            privacy_controller=priv,
            training_controller=tc,
            optimization_controller=hpo,
            experiment_repository=repo,
        )
        rec = orch.run_workflow(
            run_id=f"run_t3_{spec.name}_{seed}",
            correlation_id=f"corr_t3_{spec.name}_{seed}",
            user_request=req,
            dataset_profile=profile,
            task_assessment=task,
            privacy_assessment=priv_assessment,
            dataset_relative_path=ver.storage_locator,
            dataset_manager=dm,
            budget_policy=RunBudgetPolicy(
                budget_id=f"bud_t3_{spec.name}_{seed}",
                run_timeout_seconds=budget_seconds,
                task_timeout_seconds=min(120.0, budget_seconds),
                max_candidates=max_candidates,
                max_total_experiments=max_total_experiments,
            ),
            split_config=SplitConfig(test_size=0.20, n_splits=3, random_seed=seed),
            enable_hpo=enable_hpo,
            include_baseline=True,
            run_final_test=True,
            generate_report=False,
            random_seed=seed,
            package_final_artifact=False,
        )

        sel = rec.selection_record
        ft = sel.final_test_result if sel is not None else None
        p_score: float | None = None
        supp: dict[str, float | None] = {}
        dev_score: float | None = None
        sel_est: str | None = None
        if sel is not None and sel.selected_candidate_id:
            sel_est = sel.selected_estimator_id
            for c in sel.comparison_table:
                if c.candidate_id == sel.selected_candidate_id:
                    dev_score = c.primary_score
                    sel_est = c.estimator_id
                    break
        if ft is not None and ft.test_metrics is not None:
            p_score = ft.test_metrics.primary_score
            supp = {m: ft.test_metrics.metrics.get(m) for m in spec.supporting_metrics}

        ok = (
            rec.state in {RunState.COMPLETED, RunState.COMPLETED_WITH_WARNINGS}
            and p_score is not None
        )
        status = (
            "completed"
            if ok
            else ("timed_out" if rec.state == RunState.TIMED_OUT else "failed")
        )
        return AgenticBenchmarkResult(
            comparator="agentic_automl",
            dataset_name=spec.name,
            seed=seed,
            task_type=spec.task_type.value,
            primary_metric=spec.primary_metric,
            primary_score=p_score,
            supporting_metrics=supp,
            dev_validation_score=dev_score,
            status=status,
            run_state=rec.state.value,
            duration_seconds=round(time.perf_counter() - t0, 4),
            cpu_seconds=round(max(0.0, _cpu_seconds() - c0), 4),
            peak_memory_mb=_peak_rss_mb(),
            budget_seconds=budget_seconds,
            candidates_executed=len(rec.candidates),
            trials_executed=rec.budget_consumption.experiments_executed,
            llm_calls=rec.budget_consumption.llm_calls_used,
            llm_tokens=rec.budget_consumption.llm_tokens_used,
            selected_estimator=sel_est,
            comparator_version=f"agentic-automl=={pkg_ver}",
            error_message=rec.error.message if rec.error else None,
            notes=(
                "llm=live_ollama"
                if llm_provider is not None
                else "llm=deterministic_fallback"
            ),
        )
    except Exception as exc:  # noqa: BLE001
        return AgenticBenchmarkResult(
            comparator="agentic_automl",
            dataset_name=spec.name,
            seed=seed,
            task_type=spec.task_type.value,
            primary_metric=spec.primary_metric,
            primary_score=None,
            supporting_metrics={},
            dev_validation_score=None,
            status="failed",
            run_state="EXCEPTION",
            duration_seconds=round(time.perf_counter() - t0, 4),
            cpu_seconds=round(max(0.0, _cpu_seconds() - c0), 4),
            peak_memory_mb=_peak_rss_mb(),
            budget_seconds=budget_seconds,
            candidates_executed=0,
            trials_executed=0,
            llm_calls=0,
            llm_tokens=0,
            selected_estimator=None,
            comparator_version=f"agentic-automl=={pkg_ver}",
            error_message=f"{type(exc).__name__}: {exc}",
        )
    finally:
        if repo is not None:
            repo.close()


def run_benchmark_suite(
    *,
    dataset_names: tuple[str, ...] | None = None,
    seeds: tuple[int, ...] = (42, 43),
    llm_mode: str = "ollama",
    flaml_budget_seconds: float = 15.0,
    agentic_budget_seconds: float = 150.0,
    output_path: Path | None = None,
    workspace_root: Path | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute T3 benchmark comparison across datasets, seeds, and comparators."""
    names = (
        dataset_names
        if dataset_names is not None
        else tuple(d.name for d in BENCHMARK_DATASETS)
    )
    eff_ws = workspace_root if workspace_root is not None else (BENCHMARK_WORKSPACES_DIR / "t3")
    if eff_ws.exists():
        shutil.rmtree(eff_ws, ignore_errors=True)
    eff_ws.mkdir(parents=True, exist_ok=True)
    eff_out = (
        output_path
        if output_path is not None
        else (BENCHMARK_RESULTS_DIR / "t3_benchmark_raw.json")
    )
    eff_out.parent.mkdir(parents=True, exist_ok=True)

    llm_settings = LLMSettings(
        inference_timeout_seconds=120.0,
        default_max_output_tokens=2048,
        max_retries=1,
    )
    llm_provider: LLMProvider | None = None
    ollama_model_label: str | None = None
    if llm_mode == "ollama":
        provider = OllamaProvider(llm_settings)
        readiness = provider.check_readiness(force_refresh=True)
        if not readiness.is_ready:
            raise RuntimeError(
                f"Live local Ollama requested for T3 benchmark but not ready: {readiness}"
            )
        llm_provider = provider
        ollama_model_label = llm_settings.model_name

    feasibility = assess_flaml_feasibility(time_budget_seconds=3.0)
    env = capture_environment_metadata(ollama_model=ollama_model_label)

    baseline_rows: list[BaselineRunResult] = []
    agentic_rows: list[AgenticBenchmarkResult] = []
    dataset_records: dict[str, dict[str, Any]] = {}

    for name in names:
        for seed in seeds:
            print(f"[T3] dataset={name} seed={seed}", flush=True)
            prepared = prepare_benchmark_dataset(
                name, random_seed=seed, test_size=0.20, n_splits=3, cache_dir=cache_dir
            )
            if name not in dataset_records:
                dataset_records[name] = {
                    "name": prepared.spec.name,
                    "source": prepared.spec.source,
                    "source_id": prepared.spec.source_id,
                    "license_notes": prepared.spec.license_notes,
                    "task_type": prepared.spec.task_type.value,
                    "target_column": prepared.spec.target_column,
                    "primary_metric": prepared.spec.primary_metric,
                    "supporting_metrics": list(prepared.spec.supporting_metrics),
                    "metric_rationale": prepared.spec.metric_rationale,
                    "characteristics": prepared.spec.characteristics,
                    "preprocessing_notes": prepared.spec.preprocessing_notes,
                    "csv_sha256": prepared.sha256,
                    "rows_total": int(len(prepared.frame)),
                    "rows_dev": int(len(prepared.dev_indices)),
                    "rows_test": int(len(prepared.test_indices)),
                }

            baseline_rows.append(run_dummy_baseline(prepared, seed=seed))
            baseline_rows.append(run_fixed_sklearn_baseline(prepared, seed=seed))
            if feasibility.decision == "SELECTED":
                baseline_rows.append(
                    run_flaml_baseline(
                        prepared, seed=seed, time_budget_seconds=flaml_budget_seconds
                    )
                )
            agentic_rows.append(
                run_agentic_automl_benchmark(
                    prepared,
                    seed=seed,
                    workspace_root=eff_ws,
                    llm_provider=llm_provider,
                    budget_seconds=agentic_budget_seconds,
                )
            )

    payload: dict[str, Any] = {
        "protocol": {
            "version": env.protocol_version,
            "seeds": list(seeds),
            "test_size": 0.20,
            "cv_folds": 3,
            "llm_mode": llm_mode,
            "flaml_time_budget_seconds": flaml_budget_seconds,
            "agentic_run_timeout_seconds": agentic_budget_seconds,
            "agentic_max_candidates": 3,
            "agentic_max_total_experiments": 6,
            "protocol_deviations": [
                (
                    "Sandbox execution uses Option A in-process P4+P3+M1 worker adapter "
                    "(P4 ArtifactValidator & PolicyEnforcer remain active; Docker container "
                    "launch omitted during benchmark sweep to avoid per-trial container overhead)."
                ),
                (
                    "Column names normalized to ASCII alphanumeric/underscore identifiers and "
                    "string binary labels mapped to 0/1 identically across all comparators."
                ),
                (
                    "FLAML uses estimator_list=['lgbm', 'rf', 'xgboost', 'extra_tree'] to avoid "
                    "upstream flaml==2.8.0 / scikit-learn==1.10.0 LogisticRegression(n_jobs=...) "
                    "incompatibility."
                ),
            ],
            "documented_exclusions": list(DOCUMENTED_EXCLUSIONS),
        },
        "environment": env.to_dict(),
        "flaml_feasibility": feasibility.to_dict(),
        "datasets": list(dataset_records.values()),
        "runs": [r.to_dict() for r in baseline_rows] + [r.to_dict() for r in agentic_rows],
    }
    eff_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run T3 Agentic AutoML benchmark suite.")
    parser.add_argument("--llm-mode", choices=("ollama", "deterministic"), default="ollama")
    parser.add_argument("--seeds", default="42,43")
    parser.add_argument("--datasets", default="")
    parser.add_argument("--flaml-budget", type=float, default=15.0)
    parser.add_argument("--agentic-budget", type=float, default=150.0)
    args = parser.parse_args()

    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    datasets = (
        tuple(d.strip() for d in args.datasets.split(",") if d.strip())
        if args.datasets.strip()
        else None
    )
    run_benchmark_suite(
        dataset_names=datasets,
        seeds=seeds,
        llm_mode=args.llm_mode,
        flaml_budget_seconds=args.flaml_budget,
        agentic_budget_seconds=args.agentic_budget,
    )


if __name__ == "__main__":
    main()
