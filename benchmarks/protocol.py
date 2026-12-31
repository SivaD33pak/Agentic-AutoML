"""T3.1 — Curated Public Tabular Benchmark Suite, Split Alignment & Reproducibility Protocol."""

from __future__ import annotations

import hashlib
import os
import platform
import re
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml, load_breast_cancer, load_diabetes, load_wine

from agentic_automl.contracts import DatasetReference
from agentic_automl.pipelines import PipelineTaskType
from agentic_automl.training import SplitBundle, SplitConfig, SplitManager

BENCHMARK_PROTOCOL_VERSION = "1.0"
BENCHMARK_ROOT = Path(__file__).resolve().parent
BENCHMARK_CACHE_DIR = BENCHMARK_ROOT / "cache"
BENCHMARK_WORKSPACES_DIR = BENCHMARK_ROOT / "workspaces"
BENCHMARK_RESULTS_DIR = BENCHMARK_ROOT / "results"

T4_SUBSET_NAMES: tuple[str, ...] = (
    "breast_cancer",
    "credit_g",
    "diabetes",
    "auto_mpg",
)

DOCUMENTED_EXCLUSIONS: tuple[dict[str, str], ...] = (
    {
        "dataset": "boston_housing",
        "reason": "Deprecated in scikit-learn due to ethical/racial-segregation concerns.",
    },
    {
        "dataset": "titanic (OpenML 40945)",
        "reason": (
            "Contains post-hoc target-leakage columns ('boat', 'body', 'home.dest') "
            "requiring domain-specific feature dropping outside generic AutoML scope."
        ),
    },
    {
        "dataset": "adult / covertype (>20k rows)",
        "reason": (
            "Excluded from initial CPU-first MVP suite so 4 comparators x multiple seeds "
            "complete within bounded local student-hardware budgets."
        ),
    },
)


@dataclass(frozen=True)
class BenchmarkDatasetSpec:
    """Versioned specification for one public tabular benchmark dataset."""

    name: str
    source: str
    source_id: str
    license_notes: str
    task_type: PipelineTaskType
    target_column: str
    primary_metric: str
    supporting_metrics: tuple[str, ...]
    metric_rationale: str
    characteristics: str
    positive_label: str | None = None
    preprocessing_notes: str = ""


BENCHMARK_DATASETS: tuple[BenchmarkDatasetSpec, ...] = (
    BenchmarkDatasetSpec(
        name="breast_cancer",
        source="scikit-learn",
        source_id="load_breast_cancer (UCI WDBC)",
        license_notes="BSD-3-Clause / UCI public research dataset",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        target_column="target",
        primary_metric="roc_auc",
        supporting_metrics=("f1", "accuracy", "precision", "recall"),
        metric_rationale=(
            "ROC-AUC evaluates ranking discrimination across thresholds on moderately "
            "imbalanced (~63/37) medical diagnosis data."
        ),
        characteristics="569 rows, 30 numeric features, 0 missing, binary classification",
        preprocessing_notes="Column names sanitized to ASCII identifiers.",
    ),
    BenchmarkDatasetSpec(
        name="wine",
        source="scikit-learn",
        source_id="load_wine (UCI Wine)",
        license_notes="BSD-3-Clause / UCI public research dataset",
        task_type=PipelineTaskType.MULTICLASS_CLASSIFICATION,
        target_column="target",
        primary_metric="f1_macro",
        supporting_metrics=("accuracy", "precision", "recall"),
        metric_rationale="Macro-F1 weights all 3 wine cultivars equally.",
        characteristics="178 rows, 13 numeric features, 0 missing, 3-class classification",
        preprocessing_notes="Column names sanitized to ASCII identifiers.",
    ),
    BenchmarkDatasetSpec(
        name="credit_g",
        source="OpenML",
        source_id="openml:31 (German Credit)",
        license_notes="Public UCI / OpenML CC0-style benchmark",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        target_column="class",
        primary_metric="f1",
        supporting_metrics=("roc_auc", "accuracy", "precision", "recall"),
        metric_rationale=(
            "F1 balances precision/recall on 70/30 imbalanced mixed-type credit risk."
        ),
        characteristics="1000 rows, 20 features (7 numeric, 13 categorical), 0 missing, binary",
        positive_label="bad",
        preprocessing_notes="Binary target mapped deterministically ('bad'->1, 'good'->0).",
    ),
    BenchmarkDatasetSpec(
        name="colic",
        source="OpenML",
        source_id="openml:27 (Horse Colic)",
        license_notes="Public UCI / OpenML benchmark",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        target_column="surgical_lesion",
        primary_metric="f1",
        supporting_metrics=("roc_auc", "accuracy", "precision", "recall"),
        metric_rationale=(
            "F1 captures surgical-lesion detection quality under ~30% missingness."
        ),
        characteristics="368 rows, 22 mixed features, heavy missingness (~24% cells), binary",
        positive_label="yes",
        preprocessing_notes="Binary target mapped deterministically ('yes'->1, 'no'->0).",
    ),
    BenchmarkDatasetSpec(
        name="diabetes",
        source="scikit-learn",
        source_id="load_diabetes (Efron et al.)",
        license_notes="BSD-3-Clause / public benchmark",
        task_type=PipelineTaskType.REGRESSION,
        target_column="target",
        primary_metric="rmse",
        supporting_metrics=("mae", "r2"),
        metric_rationale="RMSE preserves target units while penalizing larger prediction errors.",
        characteristics="442 rows, 10 numeric features, 0 missing, regression",
    ),
    BenchmarkDatasetSpec(
        name="auto_mpg",
        source="OpenML",
        source_id="openml:196 (Auto MPG)",
        license_notes="Public UCI / OpenML benchmark",
        task_type=PipelineTaskType.REGRESSION,
        target_column="class",
        primary_metric="rmse",
        supporting_metrics=("mae", "r2"),
        metric_rationale="RMSE measures MPG prediction error in native units.",
        characteristics="398 rows, 7 mixed features, 6 missing values in horsepower, regression",
    ),
    BenchmarkDatasetSpec(
        name="abalone",
        source="OpenML",
        source_id="openml:42726 (Abalone)",
        license_notes="Public UCI / OpenML benchmark",
        task_type=PipelineTaskType.REGRESSION,
        target_column="Class_number_of_rings",
        primary_metric="rmse",
        supporting_metrics=("mae", "r2"),
        metric_rationale="RMSE measures ring-count regression error on mixed tabular features.",
        characteristics="4177 rows, 8 features (7 numeric, 1 categorical), 0 missing, regression",
    ),
    BenchmarkDatasetSpec(
        name="concrete",
        source="OpenML",
        source_id="openml:4353 (Concrete Compressive Strength)",
        license_notes="Public UCI / OpenML benchmark",
        task_type=PipelineTaskType.REGRESSION,
        target_column="Concrete_compressive_strength_MPa_megapascals",
        primary_metric="rmse",
        supporting_metrics=("mae", "r2"),
        metric_rationale="RMSE measures MPa prediction error on non-linear numeric mixtures.",
        characteristics="1030 rows, 8 numeric features, 0 missing, regression",
        preprocessing_notes=(
            "Column names normalized to ASCII alphanumeric/underscore identifiers across all "
            "comparators so LightGBM/FLAML and sklearn/D1 consume identical column names."
        ),
    ),
)

DATASET_MAP: dict[str, BenchmarkDatasetSpec] = {d.name: d for d in BENCHMARK_DATASETS}


def _sanitize_col_name(col: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", str(col).strip()).strip("_")
    return cleaned or "col"


def _normalize_dataframe(df: pd.DataFrame, spec: BenchmarkDatasetSpec) -> pd.DataFrame:
    out = df.copy()
    # Deduplicate sanitized column names deterministically if collisions ever occur.
    seen: dict[str, int] = {}
    new_cols: list[str] = []
    for raw_col in out.columns:
        base = _sanitize_col_name(str(raw_col))
        cnt = seen.get(base, 0)
        seen[base] = cnt + 1
        new_cols.append(base if cnt == 0 else f"{base}_{cnt}")
    out.columns = new_cols

    # Convert categorical columns to plain strings/objects preserving NaN so CSV round-trips exact.
    for col in out.columns:
        if isinstance(out[col].dtype, pd.CategoricalDtype):
            out[col] = out[col].astype("object")

    if spec.positive_label is not None and spec.target_column in out.columns:
        pos = spec.positive_label.strip().lower()
        out[spec.target_column] = out[spec.target_column].map(
            lambda v: 1 if str(v).strip().lower() == pos else 0
        ).astype("int64")
    elif spec.task_type == PipelineTaskType.REGRESSION and spec.target_column in out.columns:
        out[spec.target_column] = pd.to_numeric(out[spec.target_column], errors="coerce")

    return out


def _load_raw_dataset(spec: BenchmarkDatasetSpec) -> pd.DataFrame:
    if spec.name == "breast_cancer":
        ds = load_breast_cancer(as_frame=True)
        return ds.frame.copy()
    if spec.name == "wine":
        ds = load_wine(as_frame=True)
        return ds.frame.copy()
    if spec.name == "diabetes":
        ds = load_diabetes(as_frame=True)
        return ds.frame.copy()
    if spec.source == "OpenML":
        did = int(spec.source_id.split(":", 1)[1].split(" ", 1)[0])
        ds = fetch_openml(data_id=did, as_frame=True, parser="auto")
        return ds.frame.copy()
    raise ValueError(f"Unsupported benchmark dataset '{spec.name}'")


@dataclass(frozen=True)
class PreparedDataset:
    """Loaded cached CSV dataset + exact SplitManager dev/test bundle."""

    spec: BenchmarkDatasetSpec
    csv_path: Path
    sha256: str
    frame: pd.DataFrame
    dataset_reference: DatasetReference
    split_bundle: SplitBundle
    dev_indices: np.ndarray
    test_indices: np.ndarray


def prepare_benchmark_dataset(
    name: str,
    *,
    random_seed: int = 42,
    test_size: float = 0.20,
    n_splits: int = 3,
    cache_dir: Path | None = None,
    override_frame: pd.DataFrame | None = None,
) -> PreparedDataset:
    """Fetch/cache a benchmark dataset and compute the authoritative SplitManager partition."""
    spec = DATASET_MAP[name]
    eff_cache = cache_dir if cache_dir is not None else BENCHMARK_CACHE_DIR
    eff_cache.mkdir(parents=True, exist_ok=True)
    csv_path = eff_cache / f"{spec.name}.csv"

    if override_frame is not None:
        df = _normalize_dataframe(override_frame, spec)
        df.to_csv(csv_path, index=False)
    elif csv_path.is_file():
        df = pd.read_csv(csv_path)
    else:
        raw = _load_raw_dataset(spec)
        df = _normalize_dataframe(raw, spec)
        df.to_csv(csv_path, index=False)

    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    ds_ref = DatasetReference(
        dataset_id=f"bench_{spec.name}",
        dataset_version="v1",
        fingerprint_sha256=digest,
        row_count=int(len(df)),
        column_count=int(df.shape[1]),
    )
    split_cfg = SplitConfig(test_size=test_size, n_splits=n_splits, random_seed=random_seed)
    bundle = SplitManager().plan_and_split(
        df,
        target_column=spec.target_column,
        task_type=spec.task_type,
        dataset_reference=ds_ref,
        split_config=split_cfg,
        allow_final_test_access=True,
    )
    return PreparedDataset(
        spec=spec,
        csv_path=csv_path,
        sha256=digest,
        frame=df,
        dataset_reference=ds_ref,
        split_bundle=bundle,
        dev_indices=bundle._dev_indices.copy(),
        test_indices=bundle._test_indices.copy(),
    )


@dataclass(frozen=True)
class EnvironmentMetadata:
    """Captured hardware/software reproducibility context (no bit-for-bit guarantee claimed)."""

    captured_at_utc: str
    protocol_version: str
    platform: str
    machine: str
    python_version: str
    cpu_count_logical: int | None
    ram_total_gb: float | None
    package_versions: dict[str, str]
    ollama_model: str | None
    sandbox_execution_mode: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def capture_environment_metadata(
    *,
    ollama_model: str | None = None,
    sandbox_execution_mode: str = "option_a_inprocess_p4_validated",
) -> EnvironmentMetadata:
    """Collect current local hardware and package versions."""
    ram_gb: float | None = None
    try:
        import psutil

        ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)
    except Exception:  # noqa: BLE001
        ram_gb = None

    pkgs: dict[str, str] = {}
    for pkg in ("numpy", "pandas", "scikit-learn", "optuna", "shap", "flaml", "psutil", "pydantic"):
        try:
            pkgs[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            pkgs[pkg] = "not_installed"

    return EnvironmentMetadata(
        captured_at_utc=datetime.now(UTC).isoformat(),
        protocol_version=BENCHMARK_PROTOCOL_VERSION,
        platform=platform.platform(),
        machine=platform.machine(),
        python_version=sys.version.split()[0],
        cpu_count_logical=os.cpu_count(),
        ram_total_gb=ram_gb,
        package_versions=pkgs,
        ollama_model=ollama_model,
        sandbox_execution_mode=sandbox_execution_mode,
    )
