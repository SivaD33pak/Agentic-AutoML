"""Offline unit tests for T3 & T4 benchmark, baseline, ablation, and profiling harnesses."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from benchmarks.ablations import (
    run_ablation_suite,
    run_privacy_dataflow_audit,
    run_validation_security_probe,
)
from benchmarks.analysis import analyze_benchmark_results
from benchmarks.baselines import (
    assess_flaml_feasibility,
    run_dummy_baseline,
    run_fixed_sklearn_baseline,
    run_flaml_baseline,
)
from benchmarks.profiling import BudgetTier, run_resource_profiling_and_report
from benchmarks.protocol import (
    BENCHMARK_DATASETS,
    BENCHMARK_PROTOCOL_VERSION,
    T4_SUBSET_NAMES,
    capture_environment_metadata,
    prepare_benchmark_dataset,
)
from benchmarks.runner import run_benchmark_suite

from agentic_automl.pipelines import PipelineTaskType


def test_t3_protocol_catalog_and_split_alignment(tmp_path: Path) -> None:
    assert BENCHMARK_PROTOCOL_VERSION == "1.0"
    assert len(BENCHMARK_DATASETS) == 8
    clf_count = sum(1 for d in BENCHMARK_DATASETS if d.task_type != PipelineTaskType.REGRESSION)
    reg_count = sum(1 for d in BENCHMARK_DATASETS if d.task_type == PipelineTaskType.REGRESSION)
    assert clf_count == 4 and reg_count == 4
    assert len(T4_SUBSET_NAMES) == 4

    # Built-in sklearn datasets prepare deterministically without network
    p1 = prepare_benchmark_dataset("breast_cancer", random_seed=42, cache_dir=tmp_path)
    p2 = prepare_benchmark_dataset("breast_cancer", random_seed=42, cache_dir=tmp_path)
    assert p1.sha256 == p2.sha256
    assert np.array_equal(p1.dev_indices, p2.dev_indices)
    assert np.array_equal(p1.test_indices, p2.test_indices)
    assert set(p1.dev_indices).isdisjoint(set(p1.test_indices))

    env = capture_environment_metadata(ollama_model=None)
    assert env.python_version
    assert env.package_versions["scikit-learn"] != "not_installed"


def test_t3_baselines_flaml_feasibility_and_analysis_offline(tmp_path: Path) -> None:
    feas = assess_flaml_feasibility(time_budget_seconds=2.0)
    assert feas.comparator_name == "flaml"
    assert feas.decision == "SELECTED", feas.error_message

    prep_clf = prepare_benchmark_dataset("wine", random_seed=42, cache_dir=tmp_path)
    d_res = run_dummy_baseline(prep_clf, seed=42)
    s_res = run_fixed_sklearn_baseline(prep_clf, seed=42)
    f_res = run_flaml_baseline(prep_clf, seed=42, time_budget_seconds=2.0)
    assert d_res.status == "completed"
    assert s_res.status == "completed"
    assert f_res.status == "completed"
    assert s_res.primary_score is not None and s_res.primary_score > 0.7

    # Synthetic credit_g override avoids OpenML network in unit suite
    rng = np.random.default_rng(9)
    syn_credit = pd.DataFrame(
        {
            "duration": rng.integers(6, 48, size=60),
            "amount": rng.uniform(500, 5000, size=60),
            "checking_status": ["A11" if i % 2 == 0 else "A12" for i in range(60)],
            "class": ["bad" if i % 3 == 0 else "good" for i in range(60)],
        }
    )
    prep_cg = prepare_benchmark_dataset(
        "credit_g", random_seed=42, cache_dir=tmp_path, override_frame=syn_credit
    )
    assert set(prep_cg.frame["class"].unique()).issubset({0, 1})

    raw = run_benchmark_suite(
        dataset_names=("breast_cancer", "diabetes"),
        seeds=(42,),
        llm_mode="deterministic",
        flaml_budget_seconds=2.0,
        agentic_budget_seconds=30.0,
        output_path=tmp_path / "t3_raw.json",
        workspace_root=tmp_path / "ws_t3",
        cache_dir=tmp_path,
    )
    assert len(raw["runs"]) == 8  # 2 datasets x 4 comparators

    summary, md = analyze_benchmark_results(
        tmp_path / "t3_raw.json",
        summary_out=tmp_path / "t3_summary.json",
        report_out=tmp_path / "t3_report.md",
    )
    assert "supplementary_mean_ranks" in summary
    assert "# T3 Benchmark & Baseline Evaluation Report" in md
    assert (tmp_path / "t3_summary.json").is_file()


@pytest.mark.slow
def test_t4_ablations_validation_privacy_and_profiling_offline(tmp_path: Path) -> None:
    probe = run_validation_security_probe(tmp_path / "p")
    assert probe["catch_rate"] == 1.0
    assert probe["blocked_pre_execution_count"] == probe["total_synthetic_probes"]

    # Ensure credit_g is cached from synthetic frame for offline privacy audit
    rng = np.random.default_rng(15)
    syn_cg = pd.DataFrame(
        {
            "duration": rng.integers(6, 48, size=100),
            "amount": rng.uniform(500, 5000, size=100),
            "checking_status": ["A11" if i % 2 == 0 else "A12" for i in range(100)],
            "class": ["bad" if i % 3 == 0 else "good" for i in range(100)],
        }
    )
    cache_dir = tmp_path / "c"
    prepare_benchmark_dataset(
        "credit_g", random_seed=42, cache_dir=cache_dir, override_frame=syn_cg
    )

    priv = run_privacy_dataflow_audit(tmp_path / "pr", llm_provider=None, cache_dir=cache_dir)
    assert priv["original_csv_sha256_preserved"] is True
    assert priv["d4_llm_context_pii_leaks"] == 0
    assert priv["counterfactual_unsanitized_dryrun_exposed_tokens"] > 0

    abl = run_ablation_suite(
        dataset_names=("breast_cancer",),
        seeds=(42,),
        llm_mode="deterministic",
        workspace_root=tmp_path / "a",
        output_path=tmp_path / "t4_abl.json",
        cache_dir=cache_dir,
    )
    fixed_pipe = [r for r in abl["runs"] if r["variant"] == "ablation_fixed_pipeline"][0]
    assert fixed_pipe["status"] == "completed", fixed_pipe["error_message"]
    assert fixed_pipe["primary_score"] is not None
    no_mem = [r for r in abl["runs"] if r["variant"] == "ablation_no_memory_reuse"][0]
    assert no_mem["e1_persisted"] is True
    assert no_mem["memory_mode"] == "ablation_disabled"

    prof, md = run_resource_profiling_and_report(
        dataset_names=("breast_cancer",),
        seeds=(42,),
        tiers=(BudgetTier("low", 20.0, 1, 2, False),),
        llm_mode="deterministic",
        ablation_raw_path=tmp_path / "t4_abl.json",
        profile_out_path=tmp_path / "t4_prof.json",
        report_out_path=tmp_path / "t4_rep.md",
        workspace_root=tmp_path / "pf",
        cache_dir=cache_dir,
    )
    assert len(prof["runs"]) == 1
    assert json.loads((tmp_path / "t4_prof.json").read_text(encoding="utf-8"))["runs"]
    assert "# T4 Mechanism Ablation & Resource Profiling Report" in md
