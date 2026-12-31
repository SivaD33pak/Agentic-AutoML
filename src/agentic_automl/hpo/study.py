"""M2.2 — Optuna study lifecycle, TPE/Random sampling, and optional pruning setup."""

from __future__ import annotations

from typing import Any

import optuna

from agentic_automl.hpo.schemas import (
    CandidateSearchSpace,
    HPOStudyConfig,
    PrunerKind,
    SamplerKind,
)
from agentic_automl.pipelines import SearchSpaceKind


class OptunaStudyManager:
    """Manages Optuna study creation, deterministic samplers, and parameter suggestions."""

    def create_study(
        self,
        config: HPOStudyConfig,
        *,
        supports_intermediate_reporting: bool = False,
    ) -> tuple[optuna.Study, bool]:
        """Create an Optuna Study with TPE/Random sampler and optional valid pruner."""
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler: optuna.samplers.BaseSampler
        if config.sampler == SamplerKind.RANDOM:
            sampler = optuna.samplers.RandomSampler(seed=config.random_seed)
        else:
            sampler = optuna.samplers.TPESampler(seed=config.random_seed)

        pruning_applied = (
            config.pruner == PrunerKind.MEDIAN and supports_intermediate_reporting
        )
        pruner: optuna.pruners.BasePruner = (
            optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=1)
            if pruning_applied
            else optuna.pruners.NopPruner()
        )

        study = optuna.create_study(
            study_name=config.study_name,
            direction=config.direction.value,
            sampler=sampler,
            pruner=pruner,
        )
        return study, pruning_applied

    def suggest_params(
        self,
        trial: optuna.trial.Trial,
        search_space: CandidateSearchSpace,
    ) -> dict[str, Any]:
        """Suggest registered parameters from a CandidateSearchSpace using Optuna ask."""
        suggested: dict[str, Any] = {}
        for dim in search_space.dimensions:
            sp = dim.space
            if sp.kind == SearchSpaceKind.INT_UNIFORM:
                assert sp.low is not None and sp.high is not None
                step = int(sp.step) if sp.step is not None else 1
                suggested[dim.optuna_name] = trial.suggest_int(
                    dim.optuna_name,
                    int(sp.low),
                    int(sp.high),
                    step=step,
                )
            elif sp.kind == SearchSpaceKind.FLOAT_UNIFORM:
                assert sp.low is not None and sp.high is not None
                suggested[dim.optuna_name] = trial.suggest_float(
                    dim.optuna_name,
                    float(sp.low),
                    float(sp.high),
                    step=float(sp.step) if sp.step is not None else None,
                    log=False,
                )
            elif sp.kind == SearchSpaceKind.FLOAT_LOG_UNIFORM:
                assert sp.low is not None and sp.high is not None
                suggested[dim.optuna_name] = trial.suggest_float(
                    dim.optuna_name,
                    float(sp.low),
                    float(sp.high),
                    log=True,
                )
            else:
                suggested[dim.optuna_name] = trial.suggest_categorical(
                    dim.optuna_name,
                    list(sp.choices),
                )
        return suggested
