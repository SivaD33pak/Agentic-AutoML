"""T3.4 — Benchmark Evidence Analysis & Reporting (XIV-160)."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from benchmarks.protocol import BENCHMARK_RESULTS_DIR


def _mean_std(vals: list[float]) -> tuple[float | None, float | None]:
    if not vals:
        return None, None
    if len(vals) == 1:
        return round(vals[0], 4), 0.0
    return round(statistics.mean(vals), 4), round(statistics.stdev(vals), 4)


def _is_minimize(metric: str) -> bool:
    return metric.strip().lower() in {"rmse", "mae", "mse", "log_loss", "mape"}


def analyze_benchmark_results(
    raw_path: Path | None = None,
    *,
    summary_out: Path | None = None,
    report_out: Path | None = None,
) -> tuple[dict[str, Any], str]:
    """Compute raw tables, separate task summaries, wins/losses, ranks & report markdown."""
    eff_raw = (
        raw_path if raw_path is not None else (BENCHMARK_RESULTS_DIR / "t3_benchmark_raw.json")
    )
    eff_sum = (
        summary_out
        if summary_out is not None
        else (BENCHMARK_RESULTS_DIR / "t3_benchmark_summary.json")
    )
    eff_rep = (
        report_out
        if report_out is not None
        else (BENCHMARK_RESULTS_DIR / "t3_benchmark_report.md")
    )

    raw = json.loads(eff_raw.read_text(encoding="utf-8"))
    runs: list[dict[str, Any]] = raw["runs"]
    datasets: list[dict[str, Any]] = raw["datasets"]
    ds_task_map = {d["name"]: d["task_type"] for d in datasets}
    ds_metric_map = {d["name"]: d["primary_metric"] for d in datasets}

    comparators = sorted({r["comparator"] for r in runs})
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in runs:
        grouped[(r["dataset_name"], r["comparator"])].append(r)

    per_dataset_summary: list[dict[str, Any]] = []
    task_ranks: dict[str, dict[str, list[float]]] = {
        "classification": defaultdict(list),
        "regression": defaultdict(list),
    }
    wins_vs_baseline: dict[str, dict[str, int]] = {
        "vs_dummy": {"win": 0, "loss": 0, "tie": 0, "incomplete": 0},
        "vs_fixed_sklearn": {"win": 0, "loss": 0, "tie": 0, "incomplete": 0},
        "vs_flaml": {"win": 0, "loss": 0, "tie": 0, "incomplete": 0},
    }

    for d in datasets:
        dname = d["name"]
        metric = d["primary_metric"]
        minimize = _is_minimize(metric)
        task_bucket = "regression" if d["task_type"] == "regression" else "classification"

        comp_stats: dict[str, dict[str, Any]] = {}
        rank_candidates: list[tuple[str, float]] = []
        for comp in comparators:
            rows = grouped.get((dname, comp), [])
            ok_scores = [
                float(r["primary_score"])
                for r in rows
                if r.get("status") == "completed" and r.get("primary_score") is not None
            ]
            durs = [
                float(r["duration_seconds"])
                for r in rows
                if r.get("duration_seconds") is not None
            ]
            m, sd = _mean_std(ok_scores)
            dm, _ = _mean_std(durs)
            comp_stats[comp] = {
                "mean_score": m,
                "std_score": sd,
                "completed_count": len(ok_scores),
                "total_count": len(rows),
                "mean_duration_s": dm,
                "statuses": [r.get("status") for r in rows],
            }
            if m is not None:
                rank_candidates.append((comp, m))

        # Rank completed comparators (1 = best). Failed comparators receive worst rank.
        rank_candidates.sort(key=lambda x: x[1], reverse=not minimize)
        ranks: dict[str, float] = {}
        for idx, (comp, _) in enumerate(rank_candidates, start=1):
            ranks[comp] = float(idx)
        for comp in comparators:
            if comp not in ranks:
                ranks[comp] = float(len(comparators))
            task_ranks[task_bucket][comp].append(ranks[comp])

        ag_mean = comp_stats.get("agentic_automl", {}).get("mean_score")
        for base_comp, key in (
            ("dummy", "vs_dummy"),
            ("fixed_sklearn", "vs_fixed_sklearn"),
            ("flaml", "vs_flaml"),
        ):
            if base_comp not in comp_stats:
                continue
            b_mean = comp_stats[base_comp].get("mean_score")
            if ag_mean is None or b_mean is None:
                wins_vs_baseline[key]["incomplete"] += 1
            elif abs(ag_mean - b_mean) < 1e-6:
                wins_vs_baseline[key]["tie"] += 1
            elif (ag_mean < b_mean) if minimize else (ag_mean > b_mean):
                wins_vs_baseline[key]["win"] += 1
            else:
                wins_vs_baseline[key]["loss"] += 1

        per_dataset_summary.append(
            {
                "dataset": dname,
                "task_type": d["task_type"],
                "primary_metric": metric,
                "direction": "minimize" if minimize else "maximize",
                "comparators": comp_stats,
                "ranks": ranks,
            }
        )

    supplementary_mean_ranks = {
        bucket: {
            comp: round(statistics.mean(vals), 3) if vals else None
            for comp, vals in comp_map.items()
        }
        for bucket, comp_map in task_ranks.items()
    }

    comparator_totals: dict[str, dict[str, Any]] = {}
    for comp in comparators:
        c_rows = [r for r in runs if r["comparator"] == comp]
        comparator_totals[comp] = {
            "total_runs": len(c_rows),
            "completed_runs": sum(1 for r in c_rows if r.get("status") == "completed"),
            "failed_or_timed_out_runs": sum(
                1 for r in c_rows if r.get("status") != "completed"
            ),
            "mean_duration_s": _mean_std(
                [
                    float(r["duration_seconds"])
                    for r in c_rows
                    if r.get("duration_seconds") is not None
                ]
            )[0],
        }

    summary = {
        "protocol": raw["protocol"],
        "environment": raw["environment"],
        "flaml_feasibility": raw["flaml_feasibility"],
        "per_dataset_summary": per_dataset_summary,
        "wins_losses_agentic_automl": wins_vs_baseline,
        "supplementary_mean_ranks": supplementary_mean_ranks,
        "comparator_completion_summary": comparator_totals,
    }
    eff_sum.parent.mkdir(parents=True, exist_ok=True)
    eff_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Build Markdown Report
    env = raw["environment"]
    flaml_f = raw["flaml_feasibility"]
    lines: list[str] = [
        "# T3 Benchmark & Baseline Evaluation Report",
        "",
        f"- **Protocol Version:** `{raw['protocol']['version']}`",
        f"- **Captured UTC:** `{env['captured_at_utc']}`",
        f"- **Environment:** `{env['platform']}` | Python `{env['python_version']}` | "
        f"CPUs: `{env['cpu_count_logical']}` | RAM: `{env['ram_total_gb']} GB`",
        f"- **LLM Mode / Model:** `{raw['protocol']['llm_mode']}` (`{env['ollama_model']}`)",
        f"- **Sandbox Execution Mode:** `{env['sandbox_execution_mode']}`",
        (
            f"- **Seeds:** `{raw['protocol']['seeds']}` "
            "(80% dev / 20% untouched final test, 3-fold CV)"
        ),
        "",
        "## 1. Conventional Comparator Feasibility (`T3.2`)",
        "",
        f"- **FLAML Decision:** `{flaml_f['decision']}` "
        f"(clf_smoke={flaml_f['classification_smoke_ok']}, "
        f"reg_smoke={flaml_f['regression_smoke_ok']}, "
        f"smoke_time={flaml_f['smoke_duration_seconds']}s, "
        f"versions={flaml_f['package_versions']})",
        f"- **Notes:** {flaml_f['notes']}",
        "",
        "## 2. Classification Task Summary (Raw Mean +/- Std across Seeds)",
        "",
        "| Dataset | Metric (Dir) | Dummy | Fixed sklearn (RF) | FLAML | Agentic AutoML |",
        "|---|---|---|---|---|---|",
    ]
    for row in per_dataset_summary:
        if ds_task_map[row["dataset"]] == "regression":
            continue
        lines.append(_format_summary_row(row))

    lines.extend(
        [
            "",
            "## 3. Regression Task Summary (Raw Mean +/- Std across Seeds)",
            "",
            "| Dataset | Metric (Dir) | Dummy | Fixed sklearn (RF) | FLAML | Agentic AutoML |",
            "|---|---|---|---|---|---|",
        ]
    )
    for row in per_dataset_summary:
        if ds_task_map[row["dataset"]] != "regression":
            continue
        lines.append(_format_summary_row(row))

    lines.extend(
        [
            "",
            "## 4. Wins / Losses / Ties (Agentic AutoML vs Comparators)",
            "",
            "| Comparison | Wins | Losses | Ties | Incomplete |",
            "|---|---|---|---|---|",
        ]
    )
    for key, counts in wins_vs_baseline.items():
        lines.append(
            f"| `{key}` | {counts['win']} | {counts['loss']} | "
            f"{counts['tie']} | {counts['incomplete']} |"
        )

    lines.extend(
        [
            "",
            "## 5. Supplementary Mean Ranks (1 = Best; Supplementary Only)",
            "",
            "| Task Family | Dummy | Fixed sklearn | FLAML | Agentic AutoML |",
            "|---|---|---|---|---|",
        ]
    )
    for bucket in ("classification", "regression"):
        rmap = supplementary_mean_ranks[bucket]
        lines.append(
            f"| `{bucket}` | {rmap.get('dummy')} | {rmap.get('fixed_sklearn')} | "
            f"{rmap.get('flaml')} | {rmap.get('agentic_automl')} |"
        )

    lines.extend(
        [
            "",
            "## 6. Completion, Failures & Runtime Context (All Individual Runs)",
            "",
            (
                "| Comparator | Dataset | Seed | Status | Primary Score | "
                "Duration (s) | CPU (s) | Peak RSS (MB) | Notes / Error |"
            ),
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for r in runs:
        sc = f"{r['primary_score']:.4f}" if r.get("primary_score") is not None else "N/A"
        note = r.get("error_message") or r.get("notes") or ""
        lines.append(
            f"| `{r['comparator']}` | `{r['dataset_name']}` | {r['seed']} | `{r['status']}` | "
            f"{sc} | {r.get('duration_seconds')} | {r.get('cpu_seconds')} | "
            f"{r.get('peak_memory_mb')} | {note[:80]} |"
        )

    lines.extend(
        [
            "",
            "## 7. Measured Findings, Protocol Deviations & Limitations",
            "",
            "### Protocol Deviations",
            *[f"- {d}" for d in raw["protocol"]["protocol_deviations"]],
            "",
            "### Documented Dataset Exclusions",
            *[
                f"- **{e['dataset']}:** {e['reason']}"
                for e in raw["protocol"]["documented_exclusions"]
            ],
            "",
            "### Limitations & Scope Boundary",
            (
                "- Measurements reflect local CPU-first execution on the listed hardware and "
                "8-dataset suite; results do not claim universal superiority or bit-for-bit "
                "reproducibility across OS/hardware."
            ),
            (
                "- Agentic AutoML includes LLM planning latency inside its total wall-clock "
                "budget, whereas conventional baselines (Dummy, Fixed sklearn, FLAML) spend "
                "100% of runtime in local ML fitting."
            ),
            (
                "- Final-test evaluation ran once per selected model under M1/M3 authorization "
                "with zero final-test leakage into planning, HPO, or model selection."
            ),
        ]
    )

    md_text = "\n".join(lines) + "\n"
    eff_rep.parent.mkdir(parents=True, exist_ok=True)
    eff_rep.write_text(md_text, encoding="utf-8")
    _ = ds_metric_map
    return summary, md_text


def _format_summary_row(row: dict[str, Any]) -> str:
    def _fmt(comp: str) -> str:
        c = row["comparators"].get(comp)
        if not c or c["mean_score"] is None:
            return f"FAIL ({c['statuses'] if c else 'N/A'})"
        return f"{c['mean_score']:.4f} +/- {c['std_score']:.4f}"

    return (
        f"| `{row['dataset']}` | `{row['primary_metric']}` ({row['direction'][:3]}) | "
        f"{_fmt('dummy')} | {_fmt('fixed_sklearn')} | {_fmt('flaml')} | "
        f"{_fmt('agentic_automl')} |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze T3 raw benchmark JSON and emit reports.")
    parser.add_argument("--raw", default=str(BENCHMARK_RESULTS_DIR / "t3_benchmark_raw.json"))
    args = parser.parse_args()
    analyze_benchmark_results(Path(args.raw))


if __name__ == "__main__":
    main()
