"""Section 06 M2 Bounded Optuna Hyperparameter Optimization (XIV-94, XIV-95–XIV-98)."""

from agentic_automl.hpo.coordinator import OptimizationController
from agentic_automl.hpo.schemas import (
    CandidateSearchSpace,
    HPOBudget,
    HPOError,
    HPOErrorCode,
    HPOStudyConfig,
    HPOSummaryResult,
    HPOTrialRecord,
    M2A4FeedbackSignal,
    PrunerKind,
    SamplerKind,
    SearchDimensionSpec,
    TrialOutcomeStatus,
    make_hpo_error,
)
from agentic_automl.hpo.search_space import SearchSpaceManager, canonical_params_hash
from agentic_automl.hpo.settings import HPOSettings
from agentic_automl.hpo.study import OptunaStudyManager

__all__ = [
    "CandidateSearchSpace",
    "HPOBudget",
    "HPOError",
    "HPOErrorCode",
    "HPOSettings",
    "HPOStudyConfig",
    "HPOSummaryResult",
    "HPOTrialRecord",
    "M2A4FeedbackSignal",
    "OptimizationController",
    "OptunaStudyManager",
    "PrunerKind",
    "SamplerKind",
    "SearchDimensionSpec",
    "SearchSpaceManager",
    "TrialOutcomeStatus",
    "canonical_params_hash",
    "make_hpo_error",
]
