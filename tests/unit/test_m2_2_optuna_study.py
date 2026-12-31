"""Tests for M2.2 — Optuna Study, TPE & Random Sampling (XIV-96)."""

from __future__ import annotations

from agentic_automl.contracts import DatasetReference
from agentic_automl.hpo import (
    HPOStudyConfig,
    OptunaStudyManager,
    PrunerKind,
    SamplerKind,
    SearchSpaceManager,
)
from agentic_automl.pipelines import (
    ColumnGroupSpec,
    EstimatorSpec,
    PipelineSpecification,
    PipelineTaskType,
    PreprocessingSpec,
    StepSpec,
)
from agentic_automl.training import MetricDirection


def _base_spec() -> PipelineSpecification:
    ds = DatasetReference(
        dataset_id="ds_m2_2",
        dataset_version="v1",
        fingerprint_sha256="d" * 64,
        row_count=50,
        column_count=3,
    )
    return PipelineSpecification(
        candidate_id="cand_m2_2",
        run_id="run_m2_2",
        dataset_reference=ds,
        target_column="y",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        columns=ColumnGroupSpec(numerical_columns=("x1", "x2")),
        preprocessing=PreprocessingSpec(
            enabled=True, numerical_steps=(StepSpec(component_id="num_imputer_median"),)
        ),
        estimator=EstimatorSpec(component_id="clf_decision_tree"),
    )


def test_tpe_and_random_sampler_reproducibility_and_pruner_guard() -> None:
    spec = _base_spec()
    space = SearchSpaceManager().derive_search_space(spec)
    study_mgr = OptunaStudyManager()

    cfg_tpe = HPOStudyConfig(
        study_name="study_tpe",
        run_id="run_m2_2",
        experiment_id="exp_m2_2",
        correlation_id="corr_m2_2",
        base_spec=spec,
        dataset_reference=spec.dataset_reference,
        primary_metric="f1",
        direction=MetricDirection.MAXIMIZE,
        sampler=SamplerKind.TPE,
        pruner=PrunerKind.MEDIAN,
        random_seed=42,
    )
    # Without intermediate fold reporting support, MedianPruner is guarded off cleanly.
    s1, pruning_on = study_mgr.create_study(cfg_tpe, supports_intermediate_reporting=False)
    assert pruning_on is False
    t1 = s1.ask()
    p1 = study_mgr.suggest_params(t1, space)

    s2, pruning_yes = study_mgr.create_study(cfg_tpe, supports_intermediate_reporting=True)
    assert pruning_yes is True
    t2 = s2.ask()
    p2 = study_mgr.suggest_params(t2, space)
    assert p1 == p2

    # Random sampler produces deterministic reproducible suggestions.
    cfg_rand = cfg_tpe.model_copy(
        update={"study_name": "study_rand", "sampler": SamplerKind.RANDOM}
    )
    sr1, _ = study_mgr.create_study(cfg_rand)
    sr2, _ = study_mgr.create_study(cfg_rand)
    assert study_mgr.suggest_params(sr1.ask(), space) == study_mgr.suggest_params(sr2.ask(), space)
