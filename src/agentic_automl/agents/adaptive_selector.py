"""A3.1–A3.4 — Adaptive budgeting, diversity detection, prioritization & equal-then-adjust."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence

from agentic_automl.agents.errors import AgentError, AgentErrorCode, make_agent_error
from agentic_automl.agents.plan_schemas import (
    ExperimentPlan,
    PlanGenerationHandoff,
    TuningIntensity,
)
from agentic_automl.agents.selection_schemas import (
    AllowanceProposal,
    CandidateAllocation,
    CandidatePriorityScore,
    CandidateSelectionResult,
    DiversityAssessment,
    ObservedCandidateEvidence,
    PairwiseSimilarity,
    PlanFeatureVector,
    RejectedCandidateDecision,
    StoppingDecision,
    TopUpRecommendation,
)
from agentic_automl.agents.settings import AgentSettings
from agentic_automl.contracts import CorrelationId, ErrorCategory, RunId
from agentic_automl.data import (
    ComplexityLevel,
    DatasetProfile,
    ExplorationScope,
    TaskUnderstandingAssessment,
    UncertaintyLevel,
)
from agentic_automl.pipelines import ComponentRegistry, get_default_registry

_DIM_WEIGHTS = {
    "model_family": 0.20,
    "estimator_id": 0.15,
    "preprocessing": 0.25,
    "feature_processing": 0.15,
    "tuning": 0.15,
    "evaluation": 0.10,
}


def _jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    union = sa | sb
    return len(sa & sb) / len(union) if union else 0.0


class AdaptiveCandidatePolicy:
    """A3.1 deterministic-first adaptive candidate allowance and count policy."""

    def __init__(self, settings: AgentSettings | None = None) -> None:
        self._settings = settings if settings is not None else AgentSettings()

    def propose_generation_allowance(
        self,
        *,
        dataset_profile: DatasetProfile,
        task_assessment: TaskUnderstandingAssessment,
        a1_max_candidates: int,
        remaining_run_seconds: float,
        remaining_llm_calls: int,
        experience_hint_count: int = 0,
        llm_advisory_note: str | None = None,
    ) -> AllowanceProposal:
        """Option A pre-generation allowance proposal for A1 authorization."""
        if a1_max_candidates <= 0 or remaining_llm_calls <= 0:
            return AllowanceProposal(
                policy_version=self._settings.a3_policy_version,
                proposed_allowance=0,
                min_bound=0,
                max_bound=0,
                can_proceed=False,
                reasons=("A1 candidate or LLM-call budget is exhausted.",),
                llm_advisory_note=llm_advisory_note,
            )

        max_affordable = int(remaining_run_seconds // self._settings.a3_min_seconds_per_candidate)
        hard_max = min(
            self._settings.a3_max_candidates,
            a1_max_candidates,
            max_affordable,
        )
        if hard_max <= 0:
            return AllowanceProposal(
                policy_version=self._settings.a3_policy_version,
                proposed_allowance=0,
                min_bound=0,
                max_bound=0,
                can_proceed=False,
                reasons=(
                    f"Remaining run time ({remaining_run_seconds:.1f}s) is below minimum "
                    f"{self._settings.a3_min_seconds_per_candidate:.1f}s per candidate.",
                ),
                llm_advisory_note=llm_advisory_note,
            )

        hard_min = min(self._settings.a3_min_candidates, hard_max)
        comp = task_assessment.complexity.level
        if comp == ComplexityLevel.LOW:
            base = self._settings.a3_low_complexity_allowance
            reasons = [f"Base allowance={base} from LOW D3 complexity."]
        elif comp == ComplexityLevel.MEDIUM:
            base = self._settings.a3_medium_complexity_allowance
            reasons = [f"Base allowance={base} from MEDIUM D3 complexity."]
        else:
            base = self._settings.a3_high_complexity_allowance
            reasons = [f"Base allowance={base} from HIGH D3 complexity."]

        if task_assessment.uncertainty.level == UncertaintyLevel.HIGH:
            base += self._settings.a3_uncertainty_bonus
            reasons.append(
                f"Added +{self._settings.a3_uncertainty_bonus} for HIGH planning uncertainty."
            )

        guidance = task_assessment.planning_guidance
        if guidance is not None:
            if guidance.exploration_scope == ExplorationScope.BROAD:
                base += 1
                reasons.append("Added +1 for BROAD D3 exploration scope.")
            elif guidance.exploration_scope == ExplorationScope.NARROW:
                base = max(hard_min, base - 1)
                reasons.append("Reduced -1 for NARROW D3 exploration scope.")

        if dataset_profile.row_count >= 50_000:
            base = max(hard_min, base - 1)
            reasons.append("Constrained -1 due to large dataset row count (>= 50k).")

        if experience_hint_count > 0:
            reasons.append(
                f"Considered {experience_hint_count} advisory prior experience record(s)."
            )

        proposed = max(hard_min, min(base, hard_max))
        reasons.append(
            f"Clamped to configured bounds [{hard_min}, {hard_max}] -> {proposed}."
        )
        return AllowanceProposal(
            policy_version=self._settings.a3_policy_version,
            proposed_allowance=proposed,
            min_bound=hard_min,
            max_bound=hard_max,
            can_proceed=True,
            reasons=tuple(reasons),
            llm_advisory_note=llm_advisory_note,
        )

    def determine_candidate_count(
        self,
        *,
        valid_diverse_count: int,
        task_assessment: TaskUnderstandingAssessment,
        a1_max_candidates: int,
        remaining_run_seconds: float,
    ) -> tuple[int, str]:
        """Compute bounded target candidate count given valid diverse plans & A1 limits."""
        if valid_diverse_count <= 0:
            return 0, "Zero valid diverse plans available."
        if a1_max_candidates <= 0:
            return 0, "A1 remaining candidate ceiling is zero."
        max_affordable = int(remaining_run_seconds // self._settings.a3_min_seconds_per_candidate)
        if max_affordable <= 0:
            return 0, (
                f"Insufficient remaining time ({remaining_run_seconds:.1f}s) for even one "
                f"candidate (min={self._settings.a3_min_seconds_per_candidate:.1f}s)."
            )

        comp = task_assessment.complexity.level
        target = (
            self._settings.a3_low_complexity_allowance
            if comp == ComplexityLevel.LOW
            else (
                self._settings.a3_medium_complexity_allowance
                if comp == ComplexityLevel.MEDIUM
                else self._settings.a3_high_complexity_allowance
            )
        )
        if task_assessment.uncertainty.level == UncertaintyLevel.HIGH:
            target += self._settings.a3_uncertainty_bonus

        hard_cap = min(
            self._settings.a3_max_candidates,
            a1_max_candidates,
            max_affordable,
            valid_diverse_count,
        )
        selected_count = max(min(self._settings.a3_min_candidates, hard_cap), min(target, hard_cap))
        return selected_count, (
            f"Target={target}, capped by hard/valid/budget limits to {selected_count} candidate(s)."
        )


class PlanDiversityAnalyzer:
    """A3.2 deterministic plan similarity and redundancy detector."""

    def __init__(self, settings: AgentSettings | None = None) -> None:
        self._settings = settings if settings is not None else AgentSettings()

    def extract_features(self, plan: ExperimentPlan) -> PlanFeatureVector:
        missing: list[str] = []
        if not plan.preprocessing.numerical_steps and not plan.preprocessing.categorical_steps:
            missing.append("preprocessing_steps")
        if plan.feature_processing.feature_selection is None:
            missing.append("feature_selection")

        num_steps = tuple(s.component_id for s in plan.preprocessing.numerical_steps)
        cat_steps = tuple(s.component_id for s in plan.preprocessing.categorical_steps)
        fs = (
            plan.feature_processing.feature_selection.component_id
            if plan.feature_processing.feature_selection is not None
            else None
        )
        params_sig = json.dumps(
            plan.model.estimator.params,
            sort_keys=True,
            separators=(",", ":"),
        )
        return PlanFeatureVector(
            plan_id=plan.plan_id,
            model_family=plan.model.model_family.lower(),
            estimator_id=plan.model.estimator.component_id,
            numerical_steps=num_steps,
            categorical_steps=cat_steps,
            feature_selector=fs,
            tuning_enabled=plan.tuning.enabled,
            tuning_intensity=plan.tuning.intensity.value,
            primary_metric=plan.evaluation.primary_metric.lower(),
            validation_protocol=plan.evaluation.validation_protocol,
            estimator_params_signature=params_sig,
            missing_fields=tuple(missing),
        )

    def compare_pair(
        self,
        a: PlanFeatureVector,
        b: PlanFeatureVector,
    ) -> PairwiseSimilarity:
        fam_sim = 1.0 if a.model_family == b.model_family else 0.0
        est_sim = 1.0 if a.estimator_id == b.estimator_id else 0.0
        if (
            a.estimator_id == b.estimator_id
            and a.estimator_params_signature != b.estimator_params_signature
        ):
            est_sim = 0.7

        prep_a = [*a.numerical_steps, *a.categorical_steps]
        prep_b = [*b.numerical_steps, *b.categorical_steps]
        prep_sim = _jaccard(prep_a, prep_b)

        if (
            (a.feature_selector is None and b.feature_selector is None)
            or a.feature_selector == b.feature_selector
        ):
            fs_sim = 1.0
        else:
            fs_sim = 0.0

        if a.tuning_enabled != b.tuning_enabled:
            tune_sim = 0.0
        elif a.tuning_intensity == b.tuning_intensity:
            tune_sim = 1.0
        else:
            tune_sim = 0.5

        eval_sim = (
            1.0
            if (
                a.primary_metric == b.primary_metric
                and a.validation_protocol == b.validation_protocol
            )
            else (0.5 if a.primary_metric == b.primary_metric else 0.0)
        )

        dim_scores = {
            "model_family": round(fam_sim, 4),
            "estimator_id": round(est_sim, 4),
            "preprocessing": round(prep_sim, 4),
            "feature_processing": round(fs_sim, 4),
            "tuning": round(tune_sim, 4),
            "evaluation": round(eval_sim, 4),
        }
        total = sum(dim_scores[k] * _DIM_WEIGHTS[k] for k in _DIM_WEIGHTS)
        total = round(min(1.0, max(0.0, total)), 4)

        is_exact = (
            a.estimator_id == b.estimator_id
            and a.estimator_params_signature == b.estimator_params_signature
            and a.numerical_steps == b.numerical_steps
            and a.categorical_steps == b.categorical_steps
            and a.feature_selector == b.feature_selector
            and a.tuning_enabled == b.tuning_enabled
            and a.tuning_intensity == b.tuning_intensity
            and a.primary_metric == b.primary_metric
            and a.validation_protocol == b.validation_protocol
        )
        if is_exact:
            total = 1.0
        is_near = (not is_exact) and total >= self._settings.a3_near_duplicate_threshold

        # Preserve meaningful alternatives that merely share a model family.
        if (
            a.model_family == b.model_family
            and (prep_sim < 0.7 or fs_sim < 1.0 or tune_sim < 0.8 or est_sim < 1.0)
            and total < self._settings.a3_near_duplicate_threshold
        ):
            explanation = (
                f"Same model_family='{a.model_family}' but meaningfully different "
                f"processing/config (similarity={total:.3f} < "
                f"{self._settings.a3_near_duplicate_threshold:.2f})."
            )
        elif is_exact:
            explanation = f"Exact structural duplicate of '{a.plan_id}' (similarity=1.000)."
        elif is_near:
            explanation = (
                f"Near-duplicate of '{a.plan_id}' (similarity={total:.3f} >= "
                f"{self._settings.a3_near_duplicate_threshold:.2f})."
            )
        else:
            explanation = f"Distinct strategy vs '{a.plan_id}' (similarity={total:.3f})."

        return PairwiseSimilarity(
            plan_a_id=a.plan_id,
            plan_b_id=b.plan_id,
            similarity=total,
            is_exact_duplicate=is_exact,
            is_near_duplicate=is_near,
            dimension_scores=dim_scores,
            explanation=explanation,
        )

    def deduplicate(
        self, plans: Sequence[ExperimentPlan]
    ) -> tuple[
        tuple[ExperimentPlan, ...],
        DiversityAssessment,
        tuple[RejectedCandidateDecision, ...],
    ]:
        """Retain diverse plans and reject exact/near duplicates with explicit reasons."""
        if not plans:
            return (
                (),
                DiversityAssessment(
                    near_duplicate_threshold=self._settings.a3_near_duplicate_threshold,
                    diversity_score=0.0,
                ),
                (),
            )

        features = [self.extract_features(p) for p in plans]
        retained: list[ExperimentPlan] = []
        retained_vecs: list[PlanFeatureVector] = []
        removed: list[PairwiseSimilarity] = []
        all_pairs: list[PairwiseSimilarity] = []
        rejections: list[RejectedCandidateDecision] = []

        for plan, vec in zip(plans, features, strict=True):
            duplicate_match: PairwiseSimilarity | None = None
            for keep_vec in retained_vecs:
                pair = self.compare_pair(keep_vec, vec)
                all_pairs.append(pair)
                if pair.is_exact_duplicate or pair.is_near_duplicate:
                    duplicate_match = pair
                    break
            if duplicate_match is not None:
                removed.append(duplicate_match)
                rejections.append(
                    RejectedCandidateDecision(
                        plan_id=plan.plan_id,
                        stage="diversity_dedup",
                        reason=duplicate_match.explanation,
                        duplicate_of_plan_id=duplicate_match.plan_a_id,
                    )
                )
            else:
                retained.append(plan)
                retained_vecs.append(vec)

        families = tuple(sorted({v.model_family for v in retained_vecs}))
        if len(retained_vecs) <= 1:
            div_score = 1.0 if len(retained_vecs) == 1 else 0.0
        else:
            retained_sims = [
                self.compare_pair(retained_vecs[i], retained_vecs[j]).similarity
                for i in range(len(retained_vecs))
                for j in range(i + 1, len(retained_vecs))
            ]
            mean_sim = sum(retained_sims) / len(retained_sims)
            div_score = round(max(0.0, min(1.0, 1.0 - mean_sim)), 4)

        assessment = DiversityAssessment(
            near_duplicate_threshold=self._settings.a3_near_duplicate_threshold,
            retained_plan_ids=tuple(p.plan_id for p in retained),
            removed_duplicates=tuple(removed),
            pairwise_comparisons=tuple(all_pairs),
            unique_model_families=families,
            diversity_score=div_score,
        )
        return tuple(retained), assessment, tuple(rejections)


class CandidatePrioritizerAndAllocator:
    """A3.3 lightweight prioritizer and equal-then-adjust resource allocator."""

    def __init__(
        self,
        settings: AgentSettings | None = None,
        registry: ComponentRegistry | None = None,
    ) -> None:
        self._settings = settings if settings is not None else AgentSettings()
        self._registry = registry if registry is not None else get_default_registry()

    def prioritize(
        self,
        plans: Sequence[ExperimentPlan],
        *,
        dataset_profile: DatasetProfile,
        task_assessment: TaskUnderstandingAssessment,
        advisory_llm_hints: Mapping[str, float] | None = None,
        experience_signal_deltas: Mapping[str, float] | None = None,
    ) -> tuple[tuple[ExperimentPlan, ...], tuple[CandidatePriorityScore, ...]]:
        """Rank plans by deterministic suitability, feasibility, diversity, and cost fit."""
        seen_families: set[str] = set()
        scored_items: list[tuple[ExperimentPlan, CandidatePriorityScore]] = []
        rows = dataset_profile.row_count
        hints = advisory_llm_hints or {}
        exp_deltas = experience_signal_deltas or {}

        for plan in plans:
            est_id = plan.model.estimator.component_id
            suitability = 0.70
            if est_id in {
                "clf_logistic_regression",
                "reg_ridge",
                "clf_random_forest",
                "reg_random_forest",
            }:
                suitability = 0.85
            elif est_id in {"clf_hist_gradient_boosting", "reg_hist_gradient_boosting"}:
                suitability = 0.82 if rows >= 50 else 0.75

            feasibility = 1.0 if self._registry.has(est_id) else 0.0
            diversity_bonus = 0.25 if plan.model.model_family.lower() not in seen_families else 0.05
            seen_families.add(plan.model.model_family.lower())

            # Penalize super-linear models on large datasets.
            resource_fit = 0.80
            if rows > 20_000 and est_id in {"clf_svc", "reg_svr", "clf_knn", "reg_knn"}:
                resource_fit = 0.30
            elif plan.tuning.intensity == TuningIntensity.THOROUGH and rows > 20_000:
                resource_fit = 0.55

            ref_score = (
                min(0.20, 0.10 * len(plan.provenance.experience_refs))
                if plan.provenance.experience_refs
                else 0.0
            )
            raw_exp_delta = float(
                exp_deltas.get(plan.plan_id, exp_deltas.get(est_id, 0.0))
            )
            bounded_exp_delta = (
                max(-0.08, min(0.08, raw_exp_delta)) if feasibility > 0.0 else 0.0
            )
            exp_score = round(max(-0.08, min(0.20, ref_score + bounded_exp_delta)), 4)
            exploration = (
                0.10 if task_assessment.uncertainty.level == UncertaintyLevel.HIGH else 0.05
            )

            # Optional advisory LLM hint is strictly small & bounded; never overrides feasibility.
            raw_hint = float(hints.get(plan.plan_id, 0.0))
            llm_delta = max(-0.05, min(0.05, raw_hint)) if feasibility > 0.0 else 0.0

            total = round(
                suitability * 0.35
                + feasibility * 0.25
                + diversity_bonus
                + resource_fit * 0.20
                + exp_score
                + exploration
                + llm_delta,
                4,
            )
            score_obj = CandidatePriorityScore(
                plan_id=plan.plan_id,
                total_score=total,
                suitability_score=suitability,
                feasibility_score=feasibility,
                diversity_bonus=diversity_bonus,
                resource_fit_score=resource_fit,
                experience_advisory_score=exp_score,
                exploration_value_score=exploration,
                llm_advisory_delta=llm_delta,
                rationale=(
                    f"Deterministic planning priority={total:.4f} "
                    f"(suitability={suitability:.2f}, resource_fit={resource_fit:.2f}, "
                    f"diversity={diversity_bonus:.2f}); advisory only, not measured performance."
                ),
            )
            scored_items.append((plan, score_obj))

        scored_items.sort(
            key=lambda item: (-item[1].total_score, item[0].plan_id),
        )
        return (
            tuple(item[0] for item in scored_items),
            tuple(item[1] for item in scored_items),
        )

    def allocate_initial_equal(
        self,
        selected_plans: Sequence[ExperimentPlan],
        *,
        candidate_ids: Sequence[str],
        available_timeout_seconds: float,
        available_trials: int,
        per_candidate_max_timeout: float | None = None,
        per_candidate_max_trials: int | None = None,
    ) -> tuple[CandidateAllocation, ...]:
        """Equal-then-adjust initial equal distribution within A1 budget ceilings."""
        n = len(selected_plans)
        if n == 0:
            return ()
        if n != len(candidate_ids):
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.INVALID_INPUT,
                    "selected_plans and candidate_ids must have identical length",
                    category=ErrorCategory.VALIDATION,
                )
            )
        if available_timeout_seconds < n * self._settings.a3_min_seconds_per_candidate:
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.ALLOCATION_EXCEEDS_LIMIT,
                    "Available timeout budget cannot support minimum per-candidate allocation",
                    category=ErrorCategory.RESOURCE,
                )
            )
        if available_trials < n:
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.ALLOCATION_EXCEEDS_LIMIT,
                    f"Available trial budget ({available_trials}) < selected count ({n})",
                    category=ErrorCategory.RESOURCE,
                )
            )

        equal_timeout = round(available_timeout_seconds / n, 3)
        if per_candidate_max_timeout is not None:
            equal_timeout = min(equal_timeout, float(per_candidate_max_timeout))

        base_trials = available_trials // n
        remainder_trials = available_trials % n
        allocations: list[CandidateAllocation] = []

        for idx, (plan, cand_id) in enumerate(zip(selected_plans, candidate_ids, strict=True)):
            extra = 1 if idx < remainder_trials else 0
            trials_for_cand = base_trials + extra
            if per_candidate_max_trials is not None:
                trials_for_cand = min(trials_for_cand, per_candidate_max_trials)
            trials_for_cand = max(1, trials_for_cand)
            rem_note = (
                "priority_order_plus_one_remainder" if extra > 0 else "equal_floor_share"
            )
            allocations.append(
                CandidateAllocation(
                    candidate_id=cand_id,
                    plan_id=plan.plan_id,
                    priority_rank=idx + 1,
                    timeout_seconds=equal_timeout,
                    max_trials=trials_for_cand,
                    allocation_phase="equal_initial",
                    remainder_policy_applied=rem_note,
                    rationale=(
                        f"Equal initial share across {n} selected candidate(s): "
                        f"{equal_timeout:.2f}s, {trials_for_cand} trial(s)."
                    ),
                )
            )
        return tuple(allocations)

    def adjust_allocations_from_evidence(
        self,
        current_allocations: Sequence[CandidateAllocation],
        *,
        observed_evidence: Sequence[ObservedCandidateEvidence],
        remaining_timeout_seconds: float,
        remaining_trials: int,
    ) -> tuple[CandidateAllocation, ...]:
        """Adjust remaining candidate allocations strictly from valid observed evidence."""
        if not current_allocations:
            return ()
        valid_ev = {ev.candidate_id: ev for ev in observed_evidence if ev.valid_evidence}
        if not valid_ev:
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.INVALID_INPUT,
                    "Equal-then-adjust reallocation requires valid observed execution evidence",
                    category=ErrorCategory.VALIDATION,
                )
            )
        if remaining_timeout_seconds <= 0.0 or remaining_trials < len(current_allocations):
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.ALLOCATION_EXCEEDS_LIMIT,
                    "Remaining A1 budget cannot support adjusted allocations",
                    category=ErrorCategory.RESOURCE,
                )
            )

        weights: list[float] = []
        for alloc in current_allocations:
            ev = valid_ev.get(alloc.candidate_id)
            if ev is None:
                weights.append(1.0)
            elif not ev.feasible:
                weights.append(0.25)
            else:
                # Favor candidates making solid progress per observed second.
                eff_progress = max(0.2, ev.observed_progress)
                weights.append(1.0 + eff_progress)

        weight_sum = sum(weights)
        raw_trials = [max(1, int(math.floor(remaining_trials * (w / weight_sum)))) for w in weights]
        # Ensure sum never exceeds remaining_trials.
        while sum(raw_trials) > remaining_trials:
            for idx in range(len(raw_trials) - 1, -1, -1):
                if raw_trials[idx] > 1 and sum(raw_trials) > remaining_trials:
                    raw_trials[idx] -= 1

        adjusted: list[CandidateAllocation] = []
        for alloc, w, trials_i in zip(current_allocations, weights, raw_trials, strict=True):
            t_share = round(remaining_timeout_seconds * (w / weight_sum), 3)
            adjusted.append(
                CandidateAllocation(
                    candidate_id=alloc.candidate_id,
                    plan_id=alloc.plan_id,
                    priority_rank=alloc.priority_rank,
                    timeout_seconds=max(1.0, t_share),
                    max_trials=trials_i,
                    allocation_phase="adjusted",
                    remainder_policy_applied="evidence_weighted_floor",
                    rationale=(
                        f"Adjusted from valid observed evidence (weight={w:.2f}): "
                        f"{t_share:.2f}s, {trials_i} trial(s)."
                    ),
                )
            )
        return tuple(adjusted)


class AdaptiveCandidateSelector:
    """A3.4 coordinator combining count policy, diversity, priority, and equal-then-adjust."""

    def __init__(
        self,
        *,
        settings: AgentSettings | None = None,
        registry: ComponentRegistry | None = None,
    ) -> None:
        self._settings = settings if settings is not None else AgentSettings()
        self._count_policy = AdaptiveCandidatePolicy(self._settings)
        self._diversity = PlanDiversityAnalyzer(self._settings)
        self._allocator = CandidatePrioritizerAndAllocator(self._settings, registry=registry)

    @property
    def count_policy(self) -> AdaptiveCandidatePolicy:
        return self._count_policy

    @property
    def diversity_analyzer(self) -> PlanDiversityAnalyzer:
        return self._diversity

    @property
    def allocator(self) -> CandidatePrioritizerAndAllocator:
        return self._allocator

    def select_candidates(
        self,
        *,
        run_id: RunId,
        correlation_id: CorrelationId,
        handoff: PlanGenerationHandoff,
        dataset_profile: DatasetProfile,
        task_assessment: TaskUnderstandingAssessment,
        a1_max_candidates: int,
        remaining_run_seconds: float,
        remaining_trials: int,
        per_candidate_max_timeout: float | None = None,
        per_candidate_max_trials: int | None = None,
        top_ups_used: int = 0,
        advisory_llm_hints: Mapping[str, float] | None = None,
        experience_signal_deltas: Mapping[str, float] | None = None,
        candidate_id_prefix: str = "cand",
    ) -> CandidateSelectionResult:
        """Select a diverse, prioritized candidate set and propose equal-then-adjust budgets."""
        valid_plans = handoff.valid_plans
        rejections: list[RejectedCandidateDecision] = [
            RejectedCandidateDecision(
                plan_id=rej.plan_id,
                stage="a2_validation",
                reason=rej.reason,
            )
            for rej in handoff.rejected_plans
        ]

        diverse_plans, diversity_assessment, dedup_rejections = self._diversity.deduplicate(
            valid_plans
        )
        rejections.extend(dedup_rejections)

        if not diverse_plans:
            can_top_up = (
                top_ups_used < self._settings.a3_max_top_ups
                and a1_max_candidates >= 1
                and remaining_run_seconds >= self._settings.a3_min_seconds_per_candidate
                and remaining_trials >= 1
            )
            top_up = TopUpRecommendation(
                recommended=can_top_up,
                additional_allowance=min(2, a1_max_candidates) if can_top_up else 0,
                reason=(
                    "Zero valid diverse plans returned; recommend one A1-authorized top-up."
                    if can_top_up
                    else "Zero valid diverse plans and no top-up available."
                ),
            )
            return CandidateSelectionResult(
                policy_version=self._settings.a3_policy_version,
                run_id=run_id,
                correlation_id=correlation_id,
                dataset_reference=dataset_profile.dataset_reference,
                target_candidate_count=0,
                diversity_assessment=diversity_assessment,
                rejected_decisions=tuple(rejections),
                top_up_recommendation=top_up,
                stopping_decision=StoppingDecision(
                    stopped=not can_top_up,
                    stop_code="NO_VALID_PLANS" if not can_top_up else "AWAITING_TOP_UP",
                    reason="No valid diverse plans available after A2 generation.",
                ),
                remaining_budget_summary={
                    "remaining_run_seconds": round(remaining_run_seconds, 2),
                    "remaining_trials": remaining_trials,
                    "a1_max_candidates": a1_max_candidates,
                },
            )

        target_count, count_reason = self._count_policy.determine_candidate_count(
            valid_diverse_count=len(diverse_plans),
            task_assessment=task_assessment,
            a1_max_candidates=a1_max_candidates,
            remaining_run_seconds=remaining_run_seconds,
        )
        if target_count <= 0:
            return CandidateSelectionResult(
                policy_version=self._settings.a3_policy_version,
                run_id=run_id,
                correlation_id=correlation_id,
                dataset_reference=dataset_profile.dataset_reference,
                target_candidate_count=0,
                diversity_assessment=diversity_assessment,
                rejected_decisions=tuple(rejections),
                top_up_recommendation=TopUpRecommendation(
                    recommended=False,
                    additional_allowance=0,
                    reason="Remaining budget cannot support candidate execution.",
                ),
                stopping_decision=StoppingDecision(
                    stopped=True,
                    stop_code="BUDGET_EXHAUSTED",
                    reason=count_reason,
                ),
                remaining_budget_summary={
                    "remaining_run_seconds": round(remaining_run_seconds, 2),
                    "remaining_trials": remaining_trials,
                    "a1_max_candidates": a1_max_candidates,
                },
            )

        # Ensure trial count can at least allocate 1 trial per selected candidate.
        effective_count = min(target_count, remaining_trials)
        ranked_plans, priorities = self._allocator.prioritize(
            diverse_plans,
            dataset_profile=dataset_profile,
            task_assessment=task_assessment,
            advisory_llm_hints=advisory_llm_hints,
            experience_signal_deltas=experience_signal_deltas,
        )

        selected = ranked_plans[:effective_count]
        for extra_plan in ranked_plans[effective_count:]:
            rejections.append(
                RejectedCandidateDecision(
                    plan_id=extra_plan.plan_id,
                    stage="capacity_cutoff",
                    reason=f"Deprioritized beyond selected candidate count ({effective_count}).",
                )
            )

        candidate_ids = tuple(
            f"{candidate_id_prefix}_{idx + 1:02d}" for idx in range(len(selected))
        )
        allocations = self._allocator.allocate_initial_equal(
            selected,
            candidate_ids=candidate_ids,
            available_timeout_seconds=remaining_run_seconds,
            available_trials=remaining_trials,
            per_candidate_max_timeout=per_candidate_max_timeout,
            per_candidate_max_trials=per_candidate_max_trials,
        )

        # Option A: recommend at most 1 bounded top-up if valid diverse set fell short of target.
        desired_allowance = min(
            self._settings.a3_max_candidates,
            a1_max_candidates,
            int(remaining_run_seconds // self._settings.a3_min_seconds_per_candidate),
        )
        can_top_up = (
            top_ups_used < self._settings.a3_max_top_ups
            and len(selected) < desired_allowance
            and len(diversity_assessment.unique_model_families) < 2
            and remaining_trials > len(selected)
        )
        top_up = TopUpRecommendation(
            recommended=can_top_up,
            additional_allowance=max(1, desired_allowance - len(selected)) if can_top_up else 0,
            reason=(
                "Valid diverse set has < 2 model families and budget supports one bounded top-up."
                if can_top_up
                else "Selection meets diversity/budget bounds or top-up limit reached."
            ),
        )

        stop_decision = StoppingDecision(
            stopped=True,
            stop_code="CANDIDATE_BUDGET_SATISFIED",
            reason=count_reason,
        )
        return CandidateSelectionResult(
            policy_version=self._settings.a3_policy_version,
            run_id=run_id,
            correlation_id=correlation_id,
            dataset_reference=dataset_profile.dataset_reference,
            target_candidate_count=effective_count,
            selected_plans=selected,
            selected_candidate_ids=candidate_ids,
            priorities=priorities,
            allocations=allocations,
            diversity_assessment=diversity_assessment,
            rejected_decisions=tuple(rejections),
            top_up_recommendation=top_up,
            stopping_decision=stop_decision,
            remaining_budget_summary={
                "remaining_run_seconds": round(remaining_run_seconds, 2),
                "remaining_trials": remaining_trials,
                "allocated_trials": sum(a.max_trials for a in allocations),
                "allocated_timeout_seconds": round(sum(a.timeout_seconds for a in allocations), 2),
            },
        )
