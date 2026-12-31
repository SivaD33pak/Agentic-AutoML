"""T4.1–T4.3 — Full-Framework Reference & Controlled One-Mechanism-at-a-Time Ablations."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.preprocessing import FunctionTransformer

from agentic_automl.agents import AgentSettings, AutoMLOrchestrator, RunBudgetPolicy, RunState
from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.evaluation import ModelSelector, SelectionPolicy
from agentic_automl.hpo import OptimizationController
from agentic_automl.llm import LLMProvider, LLMSettings, OllamaProvider
from agentic_automl.memory import ExperimentRepository, MemoryAccessContext
from agentic_automl.memory.experience_planner import ExperienceAwarePlanner
from agentic_automl.pipelines import (
    ColumnGroupSpec,
    EstimatorSpec,
    PipelineSpecification,
    PipelineTaskType,
    PreprocessingSpec,
    StepSpec,
    build_and_assemble_pipeline,
)
from agentic_automl.privacy import PrivacyController
from agentic_automl.sandbox import (
    SandboxExecutionPolicy,
    SandboxExecutionRequest,
    SandboxManager,
    SandboxMount,
    SandboxSettings,
    TrainingContextReference,
    validate_execution_policy,
    validate_ml_integrity,
    validate_pipeline_artifact,
)
from agentic_automl.storage import sha256_bytes
from agentic_automl.training import (
    EvaluationScope,
    SplitConfig,
    TrainingController,
    TrainingJobRequest,
    build_baseline_pipeline_spec,
)
from agentic_automl.training.metrics import get_metric_direction
from benchmarks.protocol import (
    BENCHMARK_RESULTS_DIR,
    BENCHMARK_WORKSPACES_DIR,
    T4_SUBSET_NAMES,
    PreparedDataset,
    capture_environment_metadata,
    prepare_benchmark_dataset,
)
from benchmarks.runner import BenchmarkOptionAAdapter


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
class AblationRunResult:
    """Measured outcome for one T4 reference or ablated run."""

    variant: str
    mechanism_isolated: str
    dataset_name: str
    seed: int
    task_type: str
    primary_metric: str
    primary_score: float | None
    status: str
    run_state: str
    duration_seconds: float
    cpu_seconds: float
    peak_rss_mb: float | None
    tracemalloc_peak_mb: float | None
    candidates_executed: int
    trials_executed: int
    llm_calls: int
    llm_tokens: int
    d4_privacy_ms: float
    e2_e3_retrieval_ms: float
    e1_persisted: bool
    memory_mode: str
    notes: str = ""
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _run_agentic_variant(
    prepared: PreparedDataset,
    *,
    variant: str,
    mechanism_isolated: str,
    seed: int,
    workspace_dir: Path,
    llm_provider: LLMProvider | None,
    agent_settings: AgentSettings,
    disable_memory_influence: bool = False,
    enable_hpo: bool = True,
    budget_seconds: float = 150.0,
    max_candidates: int = 3,
    max_total_experiments: int = 6,
    warmup_first: bool = False,
) -> AblationRunResult:
    spec = prepared.spec
    ws = ManagedWorkspace(workspace_dir)
    ws.ensure_root()

    tracemalloc.start()
    t0 = time.perf_counter()
    c0 = _cpu_seconds()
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
            request_id=f"req_t4_{variant}_{spec.name}_{seed}",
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

        t_priv0 = time.perf_counter()
        priv = PrivacyController(ws, dm)
        priv_assessment = priv.assess_and_sanitize(
            dataset_id=ver.dataset_id, version_id=ver.version_id, profile=profile
        )
        d4_ms = round((time.perf_counter() - t_priv0) * 1000.0, 3)

        sbx = SandboxManager(ws, settings=SandboxSettings(), adapter=BenchmarkOptionAAdapter())
        tc = TrainingController(sbx)
        hpo = OptimizationController(tc)
        repo = ExperimentRepository(ws)
        access_ctx = MemoryAccessContext(user_id="t4_eval", project_id="t4_proj")

        tag = variant[:8]
        short_ds = spec.name[:8]
        if warmup_first:
            warm_orch = AutoMLOrchestrator(
                workspace=ws,
                settings=agent_settings,
                llm_provider=None,
                privacy_controller=priv,
                training_controller=tc,
                optimization_controller=hpo,
                experiment_repository=repo,
            )
            warm_orch.run_workflow(
                run_id=f"w_{tag}_{short_ds}_{seed}",
                correlation_id=f"cw_{tag}_{seed}",
                user_request=req,
                dataset_profile=profile,
                task_assessment=task,
                privacy_assessment=priv_assessment,
                dataset_relative_path=ver.storage_locator,
                dataset_manager=dm,
                budget_policy=RunBudgetPolicy(
                    budget_id=f"bw_{tag}_{seed}",
                    run_timeout_seconds=budget_seconds,
                    task_timeout_seconds=min(120.0, budget_seconds),
                    max_candidates=2,
                    max_total_experiments=2,
                ),
                split_config=SplitConfig(test_size=0.20, n_splits=3, random_seed=seed),
                enable_hpo=False,
                include_baseline=True,
                run_final_test=False,
                generate_report=False,
                random_seed=seed,
                access_context=access_ctx,
                disable_memory_influence=True,
                package_final_artifact=False,
            )

        # Measure E2/E3 retrieval+planning overhead explicitly before main run
        t_ret0 = time.perf_counter()
        _ = ExperienceAwarePlanner(repository=repo).build_planning_bundle(
            run_id=f"p_{tag}_{short_ds}_{seed}",
            task_type=task.task_interpretation.task_type.value,
            dataset_profile=profile,
            access_context=access_ctx,
            primary_metric=spec.primary_metric,
            max_budget_seconds=budget_seconds,
            disable_memory_influence=disable_memory_influence,
        )
        e2_e3_ms = round((time.perf_counter() - t_ret0) * 1000.0, 3)

        # Reset run clock after warmup so measured runtime excludes warmup
        t0 = time.perf_counter()
        c0 = _cpu_seconds()

        orch = AutoMLOrchestrator(
            workspace=ws,
            settings=agent_settings,
            llm_provider=llm_provider,
            privacy_controller=priv,
            training_controller=tc,
            optimization_controller=hpo,
            experiment_repository=repo,
        )
        rec = orch.run_workflow(
            run_id=f"t4_{tag}_{short_ds}_{seed}",
            correlation_id=f"c_{tag}_{seed}",
            user_request=req,
            dataset_profile=profile,
            task_assessment=task,
            privacy_assessment=priv_assessment,
            dataset_relative_path=ver.storage_locator,
            dataset_manager=dm,
            budget_policy=RunBudgetPolicy(
                budget_id=f"b_{tag}_{seed}",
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
            access_context=access_ctx,
            disable_memory_influence=disable_memory_influence,
            package_final_artifact=False,
        )

        sel = rec.selection_record
        ft = sel.final_test_result if sel is not None else None
        p_score = ft.test_metrics.primary_score if (ft and ft.test_metrics) else None
        ok = (
            rec.state in {RunState.COMPLETED, RunState.COMPLETED_WITH_WARNINGS}
            and p_score is not None
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        return AblationRunResult(
            variant=variant,
            mechanism_isolated=mechanism_isolated,
            dataset_name=spec.name,
            seed=seed,
            task_type=spec.task_type.value,
            primary_metric=spec.primary_metric,
            primary_score=p_score,
            status="completed" if ok else "failed",
            run_state=rec.state.value,
            duration_seconds=round(time.perf_counter() - t0, 4),
            cpu_seconds=round(max(0.0, _cpu_seconds() - c0), 4),
            peak_rss_mb=_peak_rss_mb(),
            tracemalloc_peak_mb=round(peak_bytes / (1024 * 1024), 2),
            candidates_executed=len(rec.candidates),
            trials_executed=rec.budget_consumption.experiments_executed,
            llm_calls=rec.budget_consumption.llm_calls_used,
            llm_tokens=rec.budget_consumption.llm_tokens_used,
            d4_privacy_ms=d4_ms,
            e2_e3_retrieval_ms=e2_e3_ms,
            e1_persisted=bool(rec.diagnostics.get("e1_persisted", False)),
            memory_mode=str(rec.diagnostics.get("memory_mode", "unknown")),
            error_message=rec.error.message if rec.error else None,
        )
    except Exception as exc:  # noqa: BLE001
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        return AblationRunResult(
            variant=variant,
            mechanism_isolated=mechanism_isolated,
            dataset_name=spec.name,
            seed=seed,
            task_type=spec.task_type.value,
            primary_metric=spec.primary_metric,
            primary_score=None,
            status="failed",
            run_state="EXCEPTION",
            duration_seconds=round(time.perf_counter() - t0, 4),
            cpu_seconds=round(max(0.0, _cpu_seconds() - c0), 4),
            peak_rss_mb=_peak_rss_mb(),
            tracemalloc_peak_mb=None,
            candidates_executed=0,
            trials_executed=0,
            llm_calls=0,
            llm_tokens=0,
            d4_privacy_ms=0.0,
            e2_e3_retrieval_ms=0.0,
            e1_persisted=False,
            memory_mode="error",
            error_message=f"{type(exc).__name__}: {exc}",
        )
    finally:
        if repo is not None:
            repo.close()


def _run_fixed_pipeline_ablation(
    prepared: PreparedDataset,
    *,
    seed: int,
    workspace_dir: Path,
) -> AblationRunResult:
    """Mechanism 1 ablation: fixed baseline pipeline template replacing dynamic A2/P1-P3."""
    spec = prepared.spec
    ws = ManagedWorkspace(workspace_dir)
    ws.ensure_root()

    tracemalloc.start()
    t0 = time.perf_counter()
    c0 = _cpu_seconds()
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
            request_id=f"req_t4_fixedp_{spec.name}_{seed}",
            version_record=ver,
            objective_original=f"Predict {spec.target_column}",
            target_column=spec.target_column,
            target_confirmed_by_user=True,
            task_hint_override=hint,
            metric_preference=spec.primary_metric,
        )
        task = TaskAnalyzer().assess(req, profile)
        sbx = SandboxManager(ws, settings=SandboxSettings(), adapter=BenchmarkOptionAAdapter())
        tc = TrainingController(sbx)

        fixed_spec = build_baseline_pipeline_spec(
            profile,
            task,
            candidate_id="c_fp",
            run_id=f"t4_fp_{spec.name[:8]}_{seed}",
            random_state=seed,
        )
        split_cfg = SplitConfig(test_size=0.20, n_splits=3, random_seed=seed)
        job = TrainingJobRequest(
            run_id=f"t4_fp_{spec.name[:8]}_{seed}",
            experiment_id=f"e_fp_{seed}",
            candidate_id="c_fp",
            correlation_id=f"c_fp_{seed}",
            spec=fixed_spec,
            dataset_reference=profile.dataset_reference,
            target_column=spec.target_column,
            task_type=spec.task_type,
            primary_metric=spec.primary_metric,
            evaluation_scope=EvaluationScope.DEVELOPMENT_VALIDATION,
            split_config=split_cfg,
            random_seed=seed,
            is_baseline=True,
        )
        env = tc.execute_job(
            job,
            dataset_profile=profile,
            task_assessment=task,
            dataset_relative_path=ver.storage_locator,
        )
        tr_list = [env.training_result] if env.training_result is not None else []
        sel = ModelSelector().compare_and_select(
            run_id=job.run_id,
            correlation_id=job.correlation_id,
            dataset_reference=profile.dataset_reference,
            task_type=spec.task_type,
            policy=SelectionPolicy(
                primary_metric=spec.primary_metric,
                direction=get_metric_direction(spec.primary_metric),
            ),
            training_results=tr_list,
        )
        sel = ModelSelector().authorize_and_run_final_test(
            sel,
            selected_spec=fixed_spec,
            training_controller=tc,
            dataset_profile=profile,
            task_assessment=task,
            dataset_relative_path=ver.storage_locator,
            split_config=split_cfg,
            random_seed=seed,
        )
        ft = sel.final_test_result
        p_score = ft.test_metrics.primary_score if (ft and ft.test_metrics) else None
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        return AblationRunResult(
            variant="ablation_fixed_pipeline",
            mechanism_isolated="dynamic_pipeline_generation",
            dataset_name=spec.name,
            seed=seed,
            task_type=spec.task_type.value,
            primary_metric=spec.primary_metric,
            primary_score=p_score,
            status="completed" if p_score is not None else "failed",
            run_state="COMPLETED" if p_score is not None else "FAILED",
            duration_seconds=round(time.perf_counter() - t0, 4),
            cpu_seconds=round(max(0.0, _cpu_seconds() - c0), 4),
            peak_rss_mb=_peak_rss_mb(),
            tracemalloc_peak_mb=round(peak_bytes / (1024 * 1024), 2),
            candidates_executed=1,
            trials_executed=1,
            llm_calls=0,
            llm_tokens=0,
            d4_privacy_ms=0.0,
            e2_e3_retrieval_ms=0.0,
            e1_persisted=False,
            memory_mode="not_applicable",
            notes="Fixed baseline template (build_baseline_pipeline_spec) without dynamic A2/P1-P3",
        )
    except Exception as exc:  # noqa: BLE001
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        return AblationRunResult(
            variant="ablation_fixed_pipeline",
            mechanism_isolated="dynamic_pipeline_generation",
            dataset_name=spec.name,
            seed=seed,
            task_type=spec.task_type.value,
            primary_metric=spec.primary_metric,
            primary_score=None,
            status="failed",
            run_state="EXCEPTION",
            duration_seconds=round(time.perf_counter() - t0, 4),
            cpu_seconds=round(max(0.0, _cpu_seconds() - c0), 4),
            peak_rss_mb=_peak_rss_mb(),
            tracemalloc_peak_mb=None,
            candidates_executed=0,
            trials_executed=0,
            llm_calls=0,
            llm_tokens=0,
            d4_privacy_ms=0.0,
            e2_e3_retrieval_ms=0.0,
            e1_persisted=False,
            memory_mode="error",
            error_message=f"{type(exc).__name__}: {exc}",
        )
    finally:
        if repo is not None:
            repo.close()


def run_validation_security_probe(workspace_root: Path) -> dict[str, Any]:
    """Mechanism 2 safe isolated synthetic invalid/unsafe candidate probe (never disables P4)."""
    ws = ManagedWorkspace(workspace_root / "validation_probe")
    ws.ensure_root()
    csv_path = ws.resolve_path("temp/probe.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x1", "x2", "target"])
        for i in range(20):
            w.writerow([float(i), float(i % 5), i % 2])

    dm = DatasetManager(ws)
    ver = dm.ingest_local_path(csv_path).version_record
    assert ver is not None
    profile = DatasetProfiler().profile_dataset(
        dm, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="target"
    )
    req = build_normalized_request(
        request_id="req_val_probe",
        version_record=ver,
        objective_original="Probe synthetic validation",
        target_column="target",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, profile)

    valid_spec = PipelineSpecification(
        candidate_id="cand_probe_ok",
        run_id="run_probe",
        task_id="task_probe",
        dataset_reference=profile.dataset_reference,
        target_column="target",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        columns=ColumnGroupSpec(numerical_columns=("x1", "x2"), categorical_columns=()),
        preprocessing=PreprocessingSpec(
            enabled=True,
            numerical_steps=(StepSpec(component_id="num_imputer_median"),),
            categorical_steps=(),
        ),
        estimator=EstimatorSpec(component_id="clf_logistic_regression"),
        random_state=42,
    )
    assembled = build_and_assemble_pipeline(
        valid_spec, dataset_profile=profile, task_assessment=task
    )
    assert assembled.pipeline is not None
    sbx_settings = SandboxSettings()
    base_ctx = TrainingContextReference(
        target_column="target",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        evaluation_metric="f1",
    )

    probes: list[dict[str, Any]] = []

    def _probe(name: str, check_fn) -> None:
        t0 = time.perf_counter()
        blocked, detail = check_fn()
        probes.append(
            {
                "case": name,
                "blocked_pre_execution": bool(blocked),
                "validation_latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "detail": detail,
            }
        )

    # 1. Raw unstructured dict/code injection
    _probe(
        "unstructured_code_dict",
        lambda: (
            not (
                r := validate_pipeline_artifact(
                    {"code": "os.system"},
                    dataset_profile=profile,
                    task_assessment=task,
                )
            ).valid,
            r.failure_reasons[0] if r.failure_reasons else "passed",
        ),
    )
    # 2. Disallowed FunctionTransformer inside Pipeline
    bad_pipe = assembled.pipeline
    from sklearn.base import clone

    tampered = clone(bad_pipe)
    tampered.steps[0] = ("preprocessor", FunctionTransformer())
    tampered_art = type(assembled)(
        pipeline=tampered,
        result=assembled.result,
        spec=assembled.spec,
        preprocessing_result=assembled.preprocessing_result,
    )
    _probe(
        "disallowed_function_transformer",
        lambda: (
            not (
                r := validate_pipeline_artifact(
                    tampered_art,
                    dataset_profile=profile,
                    task_assessment=task,
                )
            ).valid,
            r.failure_reasons[0] if r.failure_reasons else "passed",
        ),
    )
    # 3. Pre-fitted pipeline state injection
    fitted_pipe = clone(bad_pipe)
    df_probe = pd.read_csv(csv_path)
    fitted_pipe.fit(df_probe[["x1", "x2"]], df_probe["target"])
    fitted_art = type(assembled)(
        pipeline=fitted_pipe,
        result=assembled.result,
        spec=assembled.spec,
        preprocessing_result=assembled.preprocessing_result,
    )
    _probe(
        "prefitted_pipeline_leakage",
        lambda: (
            not (
                r := validate_pipeline_artifact(
                    fitted_art,
                    dataset_profile=profile,
                    task_assessment=task,
                )
            ).valid,
            r.failure_reasons[0] if r.failure_reasons else "passed",
        ),
    )
    # 4. Target column leaked into feature branch
    leak_spec = valid_spec.model_copy(
        update={
            "columns": ColumnGroupSpec(
                numerical_columns=("x1", "x2", "target"),
                categorical_columns=(),
            )
        }
    )
    leak_req = SandboxExecutionRequest.model_construct(
        run_id="run_probe",
        candidate_id="cand_leak",
        correlation_id="corr_probe",
        spec=leak_spec,
        dataset_profile=profile,
        task_assessment=task,
        policy=SandboxExecutionPolicy(image=sbx_settings.approved_image),
        training_context=base_ctx,
    )

    def _check_target_leak() -> tuple[bool, str]:
        chk = validate_ml_integrity(
            leak_spec,
            dataset_profile=profile,
            task_assessment=task,
            request=leak_req,
        )
        return (
            any(not c.passed for c in chk),
            next((c.message for c in chk if not c.passed), "passed"),
        )

    _probe("target_in_features_ml_integrity", _check_target_leak)
    # 5. Network enabled policy violation
    net_req = SandboxExecutionRequest(
        run_id="run_probe",
        candidate_id="cand_net",
        correlation_id="corr_probe",
        spec=valid_spec,
        dataset_profile=profile,
        task_assessment=task,
        policy=SandboxExecutionPolicy(image=sbx_settings.approved_image, network_disabled=False),
        training_context=base_ctx,
    )
    _probe(
        "network_enabled_policy_violation",
        lambda: (
            not (
                pr := validate_execution_policy(net_req, workspace=ws, settings=sbx_settings)
            ).allowed,
            pr.failure_reasons[0] if pr.failure_reasons else "allowed",
        ),
    )
    # 6. Forbidden privacy mapping mount
    mount_req = SandboxExecutionRequest(
        run_id="run_probe",
        candidate_id="cand_mnt",
        correlation_id="corr_probe",
        spec=valid_spec,
        dataset_profile=profile,
        task_assessment=task,
        policy=SandboxExecutionPolicy(
            image=sbx_settings.approved_image,
            mounts=(
                SandboxMount(host_relative_path="privacy/mappings", container_path="/mnt/priv"),
            ),
        ),
        training_context=base_ctx,
    )
    _probe(
        "forbidden_privacy_mount",
        lambda: (
            not (
                pr := validate_execution_policy(mount_req, workspace=ws, settings=sbx_settings)
            ).allowed,
            pr.failure_reasons[0] if pr.failure_reasons else "allowed",
        ),
    )

    blocked_n = sum(1 for p in probes if p["blocked_pre_execution"])
    return {
        "mechanism": "deterministic_validation_and_security",
        "note": (
            "Evaluated using controlled synthetic invalid/unsafe candidate cases; "
            "production P4 security is never disabled."
        ),
        "total_synthetic_probes": len(probes),
        "blocked_pre_execution_count": blocked_n,
        "catch_rate": round(blocked_n / len(probes), 4),
        "mean_validation_latency_ms": round(
            sum(p["validation_latency_ms"] for p in probes) / len(probes), 3
        ),
        "probes": probes,
    }


def run_privacy_dataflow_audit(
    workspace_root: Path,
    *,
    llm_provider: LLMProvider | None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Mechanism 3 safe synthetic PII audit comparing D4-protected vs counterfactual dry-run."""
    ws = ManagedWorkspace(workspace_root / "privacy_audit")
    ws.ensure_root()

    base = prepare_benchmark_dataset(
        "credit_g", random_seed=42, test_size=0.20, n_splits=3, cache_dir=cache_dir
    )
    df = base.frame.copy().iloc[:80].reset_index(drop=True)
    df["synthetic_email"] = [f"audit.user{i:04d}@example.test" for i in range(len(df))]
    df["synthetic_phone"] = [f"555-01{i:02d}" for i in range(len(df))]
    pii_csv = ws.resolve_path("temp/credit_g_synthetic_pii.csv")
    pii_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(pii_csv, index=False)
    orig_sha = sha256_bytes(pii_csv.read_bytes()).digest

    dm = DatasetManager(ws)
    ver = dm.ingest_local_path(pii_csv).version_record
    assert ver is not None
    profile = DatasetProfiler().profile_dataset(
        dm, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="class"
    )
    req = build_normalized_request(
        request_id="req_priv_audit",
        version_record=ver,
        objective_original="Predict credit class",
        target_column="class",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
        metric_preference="f1",
    )
    task = TaskAnalyzer().assess(req, profile)

    t_d4 = time.perf_counter()
    priv = PrivacyController(ws, dm)
    priv_assessment = priv.assess_and_sanitize(
        dataset_id=ver.dataset_id, version_id=ver.version_id, profile=profile
    )
    d4_ms = round((time.perf_counter() - t_d4) * 1000.0, 3)

    sanitized_json = (
        priv_assessment.sanitized_context.model_dump_json()
        if priv_assessment.sanitized_context is not None
        else ""
    )
    sent_to_llm_tokens = [
        tok
        for tok in ("audit.user0000@example.test", "555-0100", "synthetic_email", "synthetic_phone")
        if tok in sanitized_json
    ]

    # Run full D4-protected orchestrator and inspect persisted E1 DB for any leaked synthetic PII
    sbx = SandboxManager(ws, settings=SandboxSettings(), adapter=BenchmarkOptionAAdapter())
    tc = TrainingController(sbx)
    repo = ExperimentRepository(ws)
    try:
        orch = AutoMLOrchestrator(
            workspace=ws,
            settings=AgentSettings(a1_max_candidates=2, a1_max_total_experiments=4),
            llm_provider=llm_provider,
            privacy_controller=priv,
            training_controller=tc,
            experiment_repository=repo,
        )
        rec = orch.run_workflow(
            run_id="run_priv_audit",
            correlation_id="corr_priv_audit",
            user_request=req,
            dataset_profile=profile,
            task_assessment=task,
            privacy_assessment=priv_assessment,
            dataset_relative_path=ver.storage_locator,
            dataset_manager=dm,
            split_config=SplitConfig(test_size=0.20, n_splits=3, random_seed=42),
            enable_hpo=False,
            run_final_test=True,
            generate_report=True,
            package_final_artifact=False,
        )
    finally:
        repo.close()

    after_sha = sha256_bytes(pii_csv.read_bytes()).digest
    db_bytes = (ws.root / "experiments" / "experiments.sqlite3").read_bytes().decode(
        "utf-8", errors="ignore"
    )
    report_html = rec.report.html_content if rec.report else ""
    exposed_in_d4_outputs = [
        tok
        for tok in ("audit.user0000@example.test", "555-0100")
        if tok in sanitized_json or tok in db_bytes or tok in report_html
    ]
    # Counterfactual unsanitized raw preview (purely in-memory dry-run audit)
    raw_preview_text = df.head(5).to_csv(index=False)
    counterfactual_exposed_tokens = sum(
        1 for i in range(5) if f"audit.user{i:04d}@example.test" in raw_preview_text
    ) + sum(1 for i in range(5) if f"555-01{i:02d}" in raw_preview_text)

    return {
        "mechanism": "privacy_aware_automl",
        "dataset": "credit_g_synthetic_pii (80 rows, synthetic @example.test & 555-01xx)",
        "d4_overhead_ms": d4_ms,
        "original_csv_sha256_preserved": orig_sha == after_sha,
        "d4_llm_context_pii_leaks": len(exposed_in_d4_outputs),
        "d4_sanitized_column_tokens_present": sent_to_llm_tokens,
        "counterfactual_unsanitized_dryrun_exposed_tokens": counterfactual_exposed_tokens,
        "run_state": rec.state.value,
        "notes": (
            "Measured using synthetic PII only; counterfactual exposure reflects an in-memory "
            "dry-run raw-row prompt inspection without sending raw rows to an LLM."
        ),
    }


def run_ablation_suite(
    *,
    dataset_names: tuple[str, ...] = T4_SUBSET_NAMES,
    seeds: tuple[int, ...] = (42, 43, 44),
    llm_mode: str = "ollama",
    workspace_root: Path | None = None,
    output_path: Path | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute T4 full-framework reference + all 5 one-mechanism-at-a-time ablations."""
    eff_ws = (
        workspace_root
        if workspace_root is not None
        else (BENCHMARK_WORKSPACES_DIR / "t4_ablations")
    )
    if eff_ws.exists():
        shutil.rmtree(eff_ws, ignore_errors=True)
    eff_ws.mkdir(parents=True, exist_ok=True)
    eff_out = (
        output_path if output_path is not None else (BENCHMARK_RESULTS_DIR / "t4_ablation_raw.json")
    )
    eff_out.parent.mkdir(parents=True, exist_ok=True)

    llm_settings = LLMSettings(
        inference_timeout_seconds=120.0,
        default_max_output_tokens=2048,
        max_retries=1,
    )
    llm_provider: LLMProvider | None = None
    ollama_label: str | None = None
    if llm_mode == "ollama":
        provider = OllamaProvider(llm_settings)
        readiness = provider.check_readiness(force_refresh=True)
        if not readiness.is_ready:
            raise RuntimeError(f"Live Ollama required for T4 ablations: {readiness}")
        llm_provider = provider
        ollama_label = llm_settings.model_name

    env = capture_environment_metadata(ollama_model=ollama_label)
    default_agent_settings = AgentSettings(
        a1_default_run_timeout_seconds=150.0,
        a1_default_task_timeout_seconds=120.0,
        a1_max_candidates=3,
        a1_max_total_experiments=6,
    )
    fixed_budget_settings = AgentSettings(
        a1_default_run_timeout_seconds=150.0,
        a1_default_task_timeout_seconds=120.0,
        a1_max_candidates=2,
        a1_max_total_experiments=6,
        a3_low_complexity_allowance=2,
        a3_medium_complexity_allowance=2,
        a3_high_complexity_allowance=2,
        a3_uncertainty_bonus=0,
        a3_max_top_ups=0,
    )

    runs: list[AblationRunResult] = []
    for name in dataset_names:
        for seed in seeds:
            print(f"[T4-abl] dataset={name} seed={seed}", flush=True)
            prepared = prepare_benchmark_dataset(
                name, random_seed=seed, test_size=0.20, n_splits=3, cache_dir=cache_dir
            )

            # Reference: full framework with warmed-up E1 history -> E2/E3 active
            runs.append(
                _run_agentic_variant(
                    prepared,
                    variant="full_framework",
                    mechanism_isolated="reference_all_enabled",
                    seed=seed,
                    workspace_dir=eff_ws / f"ff_{name[:8]}_{seed}",
                    llm_provider=llm_provider,
                    agent_settings=default_agent_settings,
                    disable_memory_influence=False,
                    warmup_first=True,
                )
            )
            # Mechanism 1 ablation: fixed pipeline template
            runs.append(
                _run_fixed_pipeline_ablation(
                    prepared,
                    seed=seed,
                    workspace_dir=eff_ws / f"fp_{name[:8]}_{seed}",
                )
            )
            # Mechanism 4 ablation: fixed candidate budget (no adaptive allowance or top-up)
            runs.append(
                _run_agentic_variant(
                    prepared,
                    variant="ablation_fixed_budget",
                    mechanism_isolated="adaptive_planning",
                    seed=seed,
                    workspace_dir=eff_ws / f"fb_{name[:8]}_{seed}",
                    llm_provider=llm_provider,
                    agent_settings=fixed_budget_settings,
                    disable_memory_influence=False,
                    max_candidates=2,
                    warmup_first=False,
                )
            )
            # Mechanism 5 ablation: disable E2/E3 reuse while retaining E1 history
            runs.append(
                _run_agentic_variant(
                    prepared,
                    variant="ablation_no_memory_reuse",
                    mechanism_isolated="experiment_memory_e2_e3",
                    seed=seed,
                    workspace_dir=eff_ws / f"nm_{name[:8]}_{seed}",
                    llm_provider=llm_provider,
                    agent_settings=default_agent_settings,
                    disable_memory_influence=True,
                    warmup_first=True,
                )
            )

    val_probe = run_validation_security_probe(eff_ws)
    priv_audit = run_privacy_dataflow_audit(
        eff_ws, llm_provider=llm_provider, cache_dir=cache_dir
    )

    payload = {
        "protocol": {
            "version": env.protocol_version,
            "subset_datasets": list(dataset_names),
            "seeds": list(seeds),
            "llm_mode": llm_mode,
        },
        "environment": env.to_dict(),
        "runs": [r.to_dict() for r in runs],
        "validation_security_probe": val_probe,
        "privacy_dataflow_audit": priv_audit,
    }
    eff_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run T4 mechanism ablations.")
    parser.add_argument("--llm-mode", choices=("ollama", "deterministic"), default="ollama")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--datasets", default=",".join(T4_SUBSET_NAMES))
    args = parser.parse_args()

    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    datasets = tuple(d.strip() for d in args.datasets.split(",") if d.strip())
    run_ablation_suite(dataset_names=datasets, seeds=seeds, llm_mode=args.llm_mode)


if __name__ == "__main__":
    main()
