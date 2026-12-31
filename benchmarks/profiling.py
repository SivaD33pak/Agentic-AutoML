"""T4.4 — Resource, Budget-Sensitivity & Mechanism Trade-Off Profiling (XIV-164)."""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentic_automl.agents import AgentSettings
from agentic_automl.llm import LLMProvider, LLMSettings, OllamaProvider
from benchmarks.ablations import AblationRunResult, _run_agentic_variant
from benchmarks.protocol import (
    BENCHMARK_RESULTS_DIR,
    BENCHMARK_WORKSPACES_DIR,
    T4_SUBSET_NAMES,
    capture_environment_metadata,
    prepare_benchmark_dataset,
)


@dataclass(frozen=True)
class BudgetTier:
    """Budget sensitivity configuration bounded within local hardware limits."""

    name: str
    run_timeout_seconds: float
    max_candidates: int
    max_total_experiments: int
    enable_hpo: bool


DEFAULT_BUDGET_TIERS: tuple[BudgetTier, ...] = (
    BudgetTier(
        name="low",
        run_timeout_seconds=90.0,
        max_candidates=1,
        max_total_experiments=2,
        enable_hpo=False,
    ),
    BudgetTier(
        name="default",
        run_timeout_seconds=150.0,
        max_candidates=3,
        max_total_experiments=6,
        enable_hpo=True,
    ),
    BudgetTier(
        name="higher",
        run_timeout_seconds=240.0,
        max_candidates=5,
        max_total_experiments=10,
        enable_hpo=True,
    ),
)


def _mean_std(vals: list[float]) -> tuple[float | None, float | None]:
    if not vals:
        return None, None
    if len(vals) == 1:
        return round(vals[0], 4), 0.0
    return round(statistics.mean(vals), 4), round(statistics.stdev(vals), 4)


def run_resource_profiling_and_report(
    *,
    dataset_names: tuple[str, ...] = T4_SUBSET_NAMES,
    seeds: tuple[int, ...] = (42, 43, 44),
    tiers: tuple[BudgetTier, ...] = DEFAULT_BUDGET_TIERS,
    llm_mode: str = "ollama",
    ablation_raw_path: Path | None = None,
    profile_out_path: Path | None = None,
    report_out_path: Path | None = None,
    workspace_root: Path | None = None,
    cache_dir: Path | None = None,
) -> tuple[dict[str, Any], str]:
    """Execute budget-tier profiling and generate comprehensive T4 markdown report."""
    eff_ws = (
        workspace_root
        if workspace_root is not None
        else (BENCHMARK_WORKSPACES_DIR / "t4_profiling")
    )
    if eff_ws.exists():
        shutil.rmtree(eff_ws, ignore_errors=True)
    eff_ws.mkdir(parents=True, exist_ok=True)

    eff_abl = (
        ablation_raw_path
        if ablation_raw_path is not None
        else (BENCHMARK_RESULTS_DIR / "t4_ablation_raw.json")
    )
    eff_prof = (
        profile_out_path
        if profile_out_path is not None
        else (BENCHMARK_RESULTS_DIR / "t4_resource_profile.json")
    )
    eff_rep = (
        report_out_path
        if report_out_path is not None
        else (BENCHMARK_RESULTS_DIR / "t4_ablation_report.md")
    )
    eff_prof.parent.mkdir(parents=True, exist_ok=True)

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
            raise RuntimeError(f"Live Ollama required for T4 profiling: {readiness}")
        llm_provider = provider
        ollama_label = llm_settings.model_name

    env = capture_environment_metadata(ollama_model=ollama_label)

    tier_runs: list[AblationRunResult] = []
    for tier in tiers:
        settings = AgentSettings(
            a1_default_run_timeout_seconds=tier.run_timeout_seconds,
            a1_default_task_timeout_seconds=min(120.0, tier.run_timeout_seconds),
            a1_max_candidates=tier.max_candidates,
            a1_max_total_experiments=tier.max_total_experiments,
        )
        for name in dataset_names:
            for seed in seeds:
                print(f"[T4-prof] tier={tier.name} dataset={name} seed={seed}", flush=True)
                prepared = prepare_benchmark_dataset(
                    name, random_seed=seed, test_size=0.20, n_splits=3, cache_dir=cache_dir
                )
                tier_runs.append(
                    _run_agentic_variant(
                        prepared,
                        variant=f"budget_{tier.name}",
                        mechanism_isolated="budget_sensitivity",
                        seed=seed,
                        workspace_dir=eff_ws / f"{tier.name[:3]}_{name[:8]}_{seed}",
                        llm_provider=llm_provider,
                        agent_settings=settings,
                        disable_memory_influence=False,
                        enable_hpo=tier.enable_hpo,
                        budget_seconds=tier.run_timeout_seconds,
                        max_candidates=tier.max_candidates,
                        max_total_experiments=tier.max_total_experiments,
                        warmup_first=False,
                    )
                )

    profile_payload = {
        "protocol": {
            "version": env.protocol_version,
            "subset_datasets": list(dataset_names),
            "seeds": list(seeds),
            "llm_mode": llm_mode,
            "budget_tiers": [
                {
                    "name": t.name,
                    "run_timeout_seconds": t.run_timeout_seconds,
                    "max_candidates": t.max_candidates,
                    "max_total_experiments": t.max_total_experiments,
                    "enable_hpo": t.enable_hpo,
                }
                for t in tiers
            ],
        },
        "environment": env.to_dict(),
        "runs": [r.to_dict() for r in tier_runs],
    }
    eff_prof.write_text(json.dumps(profile_payload, indent=2), encoding="utf-8")

    # Build combined T4 Ablation + Resource Profiling Markdown Report
    abl_data = json.loads(eff_abl.read_text(encoding="utf-8")) if eff_abl.is_file() else {}
    abl_runs: list[dict[str, Any]] = abl_data.get("runs", [])
    val_probe: dict[str, Any] = abl_data.get("validation_security_probe", {})
    priv_audit: dict[str, Any] = abl_data.get("privacy_dataflow_audit", {})

    lines: list[str] = [
        "# T4 Mechanism Ablation & Resource Profiling Report",
        "",
        f"- **Protocol Version:** `{env.protocol_version}`",
        f"- **Captured UTC:** `{env.captured_at_utc}`",
        f"- **Hardware / Environment:** `{env.platform}` | Python `{env.python_version}` | "
        f"CPUs: `{env.cpu_count_logical}` | RAM: `{env.ram_total_gb} GB`",
        f"- **LLM Mode / Model:** `{llm_mode}` (`{env.ollama_model}`)",
        f"- **T4 Dataset Subset:** `{list(dataset_names)}` | **Repeats (Seeds):** `{list(seeds)}`",
        "",
        "## 1. One-Mechanism-at-a-Time Ablation Summary (Mean +/- Std across Repeats)",
        "",
        (
            "| Dataset | Metric | Full Framework (Ref) | Fixed Pipeline (M1) | "
            "Fixed Budget (M4) | No Memory Reuse (M5, E1 kept) |"
        ),
        "|---|---|---|---|---|---|",
    ]

    by_ds_var: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in abl_runs:
        by_ds_var[(r["dataset_name"], r["variant"])].append(r)

    for dname in dataset_names:
        metric = next(
            (r["primary_metric"] for r in abl_runs if r["dataset_name"] == dname),
            "metric",
        )
        cells = []
        for var in (
            "full_framework",
            "ablation_fixed_pipeline",
            "ablation_fixed_budget",
            "ablation_no_memory_reuse",
        ):
            rows = by_ds_var.get((dname, var), [])
            vals = [float(x["primary_score"]) for x in rows if x.get("primary_score") is not None]
            m, sd = _mean_std(vals)
            cells.append(f"{m:.4f} +/- {sd:.4f}" if m is not None else "FAIL")
        lines.append(f"| `{dname}` | `{metric}` | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            (
                "## 2. Mechanism 2 — Deterministic Validation & Security Probe "
                "(Safe Isolated Synthetic Cases)"
            ),
            "",
            f"- **Catch Rate:** `{val_probe.get('blocked_pre_execution_count')}/"
            f"{val_probe.get('total_synthetic_probes')}` "
            f"(`{val_probe.get('catch_rate')}`)",
            f"- **Mean Validation Latency:** `{val_probe.get('mean_validation_latency_ms')} ms`",
            f"- **Note:** {val_probe.get('note', '')}",
            "",
            "## 3. Mechanism 3 — Privacy-Aware AutoML Data-Flow Audit (Synthetic PII Only)",
            "",
            f"- **D4 Sanitization Overhead:** `{priv_audit.get('d4_overhead_ms')} ms`",
            (
                "- **Original CSV SHA-256 Preserved:** "
                f"`{priv_audit.get('original_csv_sha256_preserved')}`"
            ),
            f"- **D4 PII Leaks (LLM context / E1 SQLite / M5 report):** "
            f"`{priv_audit.get('d4_llm_context_pii_leaks')}`",
            f"- **Counterfactual In-Memory Dry-Run Raw Exposure Tokens:** "
            f"`{priv_audit.get('counterfactual_unsanitized_dryrun_exposed_tokens')}`",
            "",
            "## 4. Budget Sensitivity & Resource Profiling (`T4.4`)",
            "",
            (
                "| Budget Tier | Dataset | Mean Score | Mean Wall (s) | Mean CPU (s) | "
                "Peak RSS (MB) | Mean Cands | Mean Trials | LLM Calls | LLM Tokens | "
                "Completed/Total |"
            ),
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
    )

    by_tier_ds: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in profile_payload["runs"]:
        by_tier_ds[(r["variant"], r["dataset_name"])].append(r)

    for tier in tiers:
        vname = f"budget_{tier.name}"
        for dname in dataset_names:
            rows = by_tier_ds.get((vname, dname), [])
            sc_m, _ = _mean_std(
                [float(r["primary_score"]) for r in rows if r.get("primary_score") is not None]
            )
            dur_m, _ = _mean_std([float(r["duration_seconds"]) for r in rows])
            cpu_m, _ = _mean_std([float(r["cpu_seconds"]) for r in rows])
            rss_vals = [float(r["peak_rss_mb"]) for r in rows if r.get("peak_rss_mb") is not None]
            rss_max = round(max(rss_vals), 2) if rss_vals else None
            c_m, _ = _mean_std([float(r["candidates_executed"]) for r in rows])
            t_m, _ = _mean_std([float(r["trials_executed"]) for r in rows])
            lc_m, _ = _mean_std([float(r["llm_calls"]) for r in rows])
            lt_m, _ = _mean_std([float(r["llm_tokens"]) for r in rows])
            ok_n = sum(1 for r in rows if r.get("status") == "completed")
            lines.append(
                f"| `{tier.name}` | `{dname}` | {sc_m} | {dur_m} | {cpu_m} | {rss_max} | "
                f"{c_m} | {t_m} | {lc_m} | {lt_m} | {ok_n}/{len(rows)} |"
            )

    lines.extend(
        [
            "",
            "## 5. Raw Mechanism Overhead & Trade-Off Notes",
            "",
            (
                "- All timing, CPU, RSS memory, candidate/trial, and LLM token counts above are "
                "direct measurements under local CPU-first execution (Option A P4+P3+M1 worker)."
            ),
            (
                "- In `ablation_no_memory_reuse`, `E1` persistence remained active "
                "(`e1_persisted=True`) while `E2/E3` retrieval and planning reuse were disabled "
                "(`disable_memory_influence=True`)."
            ),
            "- Essential `P4` security controls were never disabled in normal execution.",
        ]
    )

    md_text = "\n".join(lines) + "\n"
    eff_rep.write_text(md_text, encoding="utf-8")
    return profile_payload, md_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Run T4.4 budget-tier resource profiling.")
    parser.add_argument("--llm-mode", choices=("ollama", "deterministic"), default="ollama")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--datasets", default=",".join(T4_SUBSET_NAMES))
    args = parser.parse_args()

    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    datasets = tuple(d.strip() for d in args.datasets.split(",") if d.strip())
    run_resource_profiling_and_report(dataset_names=datasets, seeds=seeds, llm_mode=args.llm_mode)


if __name__ == "__main__":
    main()
