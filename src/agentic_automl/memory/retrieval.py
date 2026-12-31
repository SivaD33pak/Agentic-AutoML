"""E2.1–E2.4 Structured Experience Retrieval, Ranking, Knowledge Extraction & Privacy Delivery."""

from __future__ import annotations

import math
import sqlite3
import uuid
from collections import defaultdict

from agentic_automl.contracts import ErrorCategory
from agentic_automl.memory.errors import MemoryError, MemoryErrorCode, make_memory_error
from agentic_automl.memory.repository import ExperimentRepository
from agentic_automl.memory.retrieval_schemas import (
    CaseFailureSummary,
    CaseMetricSummary,
    CompatibilityDimension,
    EvidenceStrength,
    EvidenceType,
    ExperienceQuery,
    ExperienceRetrievalResult,
    ExtractedKnowledgeItem,
    KnowledgeCategory,
    RetrievalStatus,
    RetrievedCase,
)
from agentic_automl.memory.schemas import (
    ArtifactAvailabilityState,
    EvaluationStage,
    ExperimentRunRecord,
    RunLineageBundle,
)
from agentic_automl.memory.settings import MemorySettings


def _exp_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def _is_classification(task_type: str) -> bool:
    return task_type.lower() in {
        "binary_classification",
        "multiclass_classification",
        "classification",
    }


def _log_ratio_similarity(a: float, b: float) -> float:
    a_val = max(1.0, float(a))
    b_val = max(1.0, float(b))
    diff = abs(math.log10(a_val) - math.log10(b_val))
    return max(0.0, 1.0 - min(1.0, diff / 2.5))


def _classify_outcome_kind(run: ExperimentRunRecord, bundle: RunLineageBundle) -> str:
    has_val_metrics = any(
        m.evaluation_stage in {EvaluationStage.VALIDATION, EvaluationStage.CROSS_VALIDATION}
        for m in bundle.metrics
    )
    if run.lifecycle_status in {"COMPLETED", "COMPLETED_WITH_WARNINGS"} and has_val_metrics:
        return "success"
    if has_val_metrics and bundle.failures:
        return "partial"
    if run.lifecycle_status in {"FAILED", "CANCELLED", "TIMED_OUT"} or bundle.failures:
        return "failure"
    if has_val_metrics:
        return "partial"
    return "inconclusive"


class ExperienceRetriever:
    """E2 engine performing structured compatibility matching, ranking & extraction."""

    def __init__(
        self,
        repository: ExperimentRepository | None,
        settings: MemorySettings | None = None,
    ) -> None:
        self._repo = repository
        self._settings = settings if settings is not None else MemorySettings()

    def _score_case(
        self,
        query: ExperienceQuery,
        bundle: RunLineageBundle,
    ) -> tuple[
        float,
        float,
        tuple[CompatibilityDimension, ...],
        tuple[str, ...],
        tuple[str, ...],
        tuple[str, ...],
    ]:
        run = bundle.run
        q_desc = query.dataset_descriptor
        h_desc = run.dataset_descriptor
        matches: list[str] = []
        mismatches: list[str] = []
        caveats: list[str] = []

        # 1. Task compatibility (hard incompatibility if classification vs regression)
        q_task = query.task_type.lower()
        h_task = run.task_type.lower()
        if q_task == h_task:
            task_score = 1.0
            matches.append(f"Exact task match ({h_task})")
        elif _is_classification(q_task) and _is_classification(h_task):
            task_score = 0.65
            matches.append(f"Related classification task ({h_task} vs {q_task})")
            mismatches.append(f"Task subtype differs ({h_task} vs {q_task})")
        else:
            task_score = 0.0
            mismatches.append(f"Incompatible task polarity ({h_task} vs {q_task})")

        # 2. Dataset scale similarity (rows & columns)
        row_sim = _log_ratio_similarity(q_desc.row_count, h_desc.row_count)
        col_sim = _log_ratio_similarity(q_desc.column_count, h_desc.column_count)
        scale_score = round(0.65 * row_sim + 0.35 * col_sim, 4)
        if scale_score >= 0.70:
            matches.append(
                f"Comparable dataset scale ({h_desc.row_count}x{h_desc.column_count} vs "
                f"{q_desc.row_count}x{q_desc.column_count})"
            )
        else:
            mismatches.append(
                f"Dataset scale differs ({h_desc.row_count}x{h_desc.column_count} vs "
                f"{q_desc.row_count}x{q_desc.column_count})"
            )

        # 3. Feature composition & categorical cardinality
        q_tot = max(1, q_desc.numerical_count + q_desc.categorical_count)
        h_tot = max(1, h_desc.numerical_count + h_desc.categorical_count)
        q_num_ratio = q_desc.numerical_count / q_tot
        h_num_ratio = h_desc.numerical_count / h_tot
        ratio_sim = max(0.0, 1.0 - abs(q_num_ratio - h_num_ratio))
        card_diff = abs(
            q_desc.max_categorical_cardinality - h_desc.max_categorical_cardinality
        )
        both_zero_card = (
            q_desc.max_categorical_cardinality == 0
            and h_desc.max_categorical_cardinality == 0
        )
        card_sim = (
            1.0
            if both_zero_card
            else max(0.2, 1.0 - min(1.0, card_diff / 100.0))
        )
        feat_score = round(0.7 * ratio_sim + 0.3 * card_sim, 4)
        if feat_score >= 0.75:
            matches.append("Similar numerical/categorical feature composition")
        else:
            mismatches.append(
                f"Feature mix differs (num/cat {h_desc.numerical_count}/{h_desc.categorical_count} "
                f"vs {q_desc.numerical_count}/{q_desc.categorical_count})"
            )

        # 4. Data quality (missingness + class imbalance)
        miss_diff = abs(q_desc.overall_missing_pct - h_desc.overall_missing_pct)
        miss_sim = max(0.0, 1.0 - min(1.0, miss_diff / 50.0))
        imb_sim = 1.0 if q_desc.is_imbalanced == h_desc.is_imbalanced else 0.45
        quality_score = round(0.6 * miss_sim + 0.4 * imb_sim, 4)
        if q_desc.is_imbalanced != h_desc.is_imbalanced:
            mismatches.append(
                f"Class imbalance mismatch (historical={h_desc.is_imbalanced}, "
                f"current={q_desc.is_imbalanced})"
            )

        # 5. Evaluation protocol & metric compatibility
        eval_score = 0.5
        if query.primary_metric and run.primary_metric:
            if query.primary_metric.lower() == run.primary_metric.lower():
                eval_score += 0.30
                matches.append(f"Same primary metric ({run.primary_metric})")
            else:
                eval_score -= 0.15
                mismatches.append(
                    f"Primary metric differs ({run.primary_metric} vs {query.primary_metric})"
                )
        if query.validation_protocol and run.validation_protocol:
            if query.validation_protocol.lower() == run.validation_protocol.lower():
                eval_score += 0.20
            else:
                mismatches.append(
                    f"Validation protocol differs ({run.validation_protocol} vs "
                    f"{query.validation_protocol})"
                )
        eval_score = round(max(0.0, min(1.0, eval_score)), 4)

        # 6. Resource / constraint compatibility
        durations = [r.duration_seconds for r in bundle.resources if r.duration_seconds is not None]
        total_dur = sum(durations) if durations else None
        if query.max_budget_seconds is not None and total_dur is not None:
            if total_dur <= query.max_budget_seconds:
                res_score = 1.0
                matches.append(f"Observed runtime ({total_dur:.2f}s) fits current budget")
            else:
                res_score = max(0.15, query.max_budget_seconds / max(0.1, total_dur))
                mismatches.append(
                    f"Observed runtime ({total_dur:.2f}s) exceeded current budget "
                    f"({query.max_budget_seconds:.2f}s)"
                )
        else:
            res_score = 0.65
            if total_dur is None:
                caveats.append("No measured runtime recorded for historical run")

        # 7. Evidence completeness
        comp_parts = [
            1.0 if bundle.plans else 0.0,
            1.0 if bundle.trials else 0.0,
            1.0 if (bundle.metrics or bundle.failures) else 0.0,
            1.0 if bundle.configs else 0.0,
        ]
        completeness = round(sum(comp_parts) / len(comp_parts), 4)
        if completeness < 0.75:
            caveats.append("Historical record has incomplete plan/config/metric provenance")

        if not run.dataset_reference_available:
            caveats.append(
                "Original dataset version was deleted; historical record is retained for "
                "reference only (rerun unavailable)"
            )

        breakdown = (
            CompatibilityDimension(
                dimension="task_compatibility",
                score=task_score,
                weight=0.30,
                explanation=f"Task alignment between '{h_task}' and '{q_task}'",
            ),
            CompatibilityDimension(
                dimension="dataset_scale_similarity",
                score=scale_score,
                weight=0.20,
                explanation="Row/column scale similarity",
            ),
            CompatibilityDimension(
                dimension="feature_composition_similarity",
                score=feat_score,
                weight=0.15,
                explanation="Numerical/categorical mix and cardinality compatibility",
            ),
            CompatibilityDimension(
                dimension="data_quality_similarity",
                score=quality_score,
                weight=0.10,
                explanation="Missingness and class-balance compatibility",
            ),
            CompatibilityDimension(
                dimension="evaluation_compatibility",
                score=eval_score,
                weight=0.10,
                explanation="Metric and validation-protocol alignment",
            ),
            CompatibilityDimension(
                dimension="resource_constraint_compatibility",
                score=round(res_score, 4),
                weight=0.05,
                explanation="Measured runtime vs current budget constraints",
            ),
            CompatibilityDimension(
                dimension="evidence_completeness",
                score=completeness,
                weight=0.10,
                explanation="Completeness of historical plans, trials, metrics, and configs",
            ),
        )

        if task_score == 0.0:
            total = 0.0
        else:
            total = round(sum(d.score * d.weight for d in breakdown), 4)
            if not bundle.metrics and not bundle.failures:
                total = round(total * 0.6, 4)

        return (
            total,
            completeness,
            breakdown,
            tuple(matches),
            tuple(mismatches),
            tuple(caveats),
        )

    def _extract_knowledge(
        self,
        *,
        cases: tuple[RetrievedCase, ...],
        bundles_by_run: dict[str, RunLineageBundle],
    ) -> tuple[ExtractedKnowledgeItem, ...]:
        items: list[ExtractedKnowledgeItem] = []

        # Track per-estimator outcomes across runs to detect recurring patterns & contradictions.
        est_success_runs: dict[str, list[tuple[str, str, CaseMetricSummary]]] = defaultdict(list)
        est_failure_runs: dict[str, list[tuple[str, str, CaseFailureSummary]]] = defaultdict(list)
        prep_counts: dict[tuple[str, ...], list[str]] = defaultdict(list)

        for case in cases:
            bundle = bundles_by_run[case.run_id]
            run = bundle.run
            is_sanitized = run.d4_sanitized

            plan_by_id = {p.plan_id: p for p in bundle.plans}
            trial_by_cand = {t.candidate_id: t for t in bundle.trials}

            # Best non-final-test validation/CV metric per estimator in this case.
            val_metrics = [
                m
                for m in case.pre_selection_metrics
                if m.evaluation_stage
                in {EvaluationStage.VALIDATION, EvaluationStage.CROSS_VALIDATION}
            ]
            seen_est_for_run: set[str] = set()
            for met in val_metrics:
                est_id = met.estimator_id
                if not est_id and met.candidate_id and met.candidate_id in trial_by_cand:
                    est_id = trial_by_cand[met.candidate_id].estimator_id
                if not est_id:
                    continue

                exp_id = met.experiment_id or case.run_id
                trial = trial_by_cand.get(met.candidate_id or "")
                plan = plan_by_id.get(trial.plan_id or "") if trial and trial.plan_id else None
                prep = trial.preprocessing_steps if trial else ()
                hparams = dict(trial.hyperparameters) if trial else {}
                fam = trial.model_family if trial else (plan.model_family if plan else None)

                # Observed result item (explicitly labeled OBSERVED_RESULT).
                items.append(
                    ExtractedKnowledgeItem(
                        experience_id=_exp_id("exp_obs"),
                        category=KnowledgeCategory.SUCCESSFUL_STRATEGY,
                        evidence_type=EvidenceType.OBSERVED_RESULT,
                        evidence_strength=(
                            EvidenceStrength.MODERATE
                            if case.relevance_score >= self._settings.e2_weak_match_ceiling
                            else EvidenceStrength.WEAK
                        ),
                        title=f"Observed {est_id} validation result in {case.run_id}",
                        summary=(
                            f"Estimator '{est_id}' achieved "
                            f"{met.metric_name}={met.metric_value:.4f} "
                            f"({met.evaluation_stage.value}, {met.evaluation_protocol}) on "
                            f"{case.dataset_id}:{case.dataset_version}."
                        ),
                        estimator_id=est_id,
                        model_family=fam,
                        preprocessing_steps=prep,
                        hyperparameters=hparams,
                        applicable_task_types=(case.task_type,),
                        applicable_conditions=case.matches,
                        observed_metric_name=met.metric_name,
                        observed_metric_value=met.metric_value,
                        observed_metric_direction=met.direction,
                        evaluation_stage=met.evaluation_stage,
                        evaluation_protocol=met.evaluation_protocol,
                        split_identity=met.split_identity,
                        measured_duration_seconds=case.measured_duration_seconds,
                        supporting_run_ids=(case.run_id,),
                        supporting_experiment_ids=(exp_id,),
                        support_count=1,
                        contradiction_count=0,
                        limitations=case.mismatches + case.caveats + (
                            "Single observed experiment; not a universal rule.",
                        ),
                        privacy_scope=case.privacy_scope,
                        sanitized_verified=is_sanitized,
                        artifact_availability=(
                            ArtifactAvailabilityState.UNAVAILABLE
                            if case.unavailable_artifact_count > 0
                            else (
                                ArtifactAvailabilityState.AVAILABLE
                                if case.artifact_refs
                                else ArtifactAvailabilityState.UNKNOWN
                            )
                        ),
                    )
                )

                if est_id not in seen_est_for_run:
                    seen_est_for_run.add(est_id)
                    est_success_runs[est_id].append((case.run_id, exp_id, met))
                if prep:
                    prep_counts[prep].append(case.run_id)

            for fail in case.failures:
                est_id = fail.estimator_id or "unknown_estimator"
                exp_id = case.run_id
                est_failure_runs[est_id].append((case.run_id, exp_id, fail))
                items.append(
                    ExtractedKnowledgeItem(
                        experience_id=_exp_id("exp_fail"),
                        category=KnowledgeCategory.FAILURE_CAUTION,
                        evidence_type=EvidenceType.OBSERVED_RESULT,
                        evidence_strength=EvidenceStrength.MODERATE,
                        title=f"Observed {fail.failure_category.value} failure with {est_id}",
                        summary=(
                            f"Run {case.run_id} recorded {fail.failure_category.value} "
                            f"failure for '{est_id}': {fail.diagnostic_summary}"
                        ),
                        estimator_id=fail.estimator_id,
                        failure_category=fail.failure_category,
                        applicable_task_types=(case.task_type,),
                        applicable_conditions=case.matches,
                        supporting_run_ids=(case.run_id,),
                        supporting_experiment_ids=(exp_id,),
                        support_count=1,
                        limitations=case.mismatches + (
                            "Observed failure in one historical context; does not permanently "
                            "exclude this estimator under different preprocessing/data.",
                        ),
                        privacy_scope=case.privacy_scope,
                        sanitized_verified=is_sanitized,
                    )
                )

            if case.measured_duration_seconds is not None:
                items.append(
                    ExtractedKnowledgeItem(
                        experience_id=_exp_id("exp_res"),
                        category=KnowledgeCategory.RESOURCE_OBSERVATION,
                        evidence_type=EvidenceType.OBSERVED_RESULT,
                        evidence_strength=EvidenceStrength.MODERATE,
                        title=f"Observed runtime for {case.run_id}",
                        summary=(
                            f"Measured duration was {case.measured_duration_seconds:.2f}s "
                            f"on dataset scale {bundle.run.dataset_descriptor.row_count}x"
                            f"{bundle.run.dataset_descriptor.column_count}."
                        ),
                        applicable_task_types=(case.task_type,),
                        measured_duration_seconds=case.measured_duration_seconds,
                        supporting_run_ids=(case.run_id,),
                        supporting_experiment_ids=case.source_experiment_ids or (case.run_id,),
                        support_count=1,
                        limitations=(
                            "Measured runtime observation only; does not override A1/A3 budgets.",
                        ),
                        privacy_scope=case.privacy_scope,
                        sanitized_verified=is_sanitized,
                    )
                )

        # Recurring pattern extraction (requires >= e2_pattern_min_support distinct runs).
        for est_id, succ_entries in est_success_runs.items():
            fail_entries = est_failure_runs.get(est_id, [])
            distinct_succ_runs = tuple(dict.fromkeys(r for r, _, _ in succ_entries))
            distinct_fail_runs = tuple(dict.fromkeys(r for r, _, _ in fail_entries))

            if succ_entries and fail_entries:
                supp_exps = tuple(dict.fromkeys(e for _, e, _ in succ_entries))
                contra_exps = tuple(dict.fromkeys(e for _, e, _ in fail_entries))
                items.append(
                    ExtractedKnowledgeItem(
                        experience_id=_exp_id("exp_contra"),
                        category=KnowledgeCategory.CONTRADICTORY_OUTCOME,
                        evidence_type=EvidenceType.RECURRING_PATTERN,
                        evidence_strength=EvidenceStrength.CONFLICTING,
                        title=f"Conflicting historical outcomes for {est_id}",
                        summary=(
                            f"Estimator '{est_id}' succeeded in {len(distinct_succ_runs)} run(s) "
                            f"but failed in {len(distinct_fail_runs)} run(s); preserve "
                            "alternatives and verify on current data."
                        ),
                        estimator_id=est_id,
                        supporting_run_ids=distinct_succ_runs,
                        supporting_experiment_ids=supp_exps,
                        contradictory_run_ids=distinct_fail_runs,
                        contradictory_experiment_ids=contra_exps,
                        support_count=len(distinct_succ_runs),
                        contradiction_count=len(distinct_fail_runs),
                        limitations=(
                            "Conflicting outcomes across runs reduce confidence; no causal claim.",
                        ),
                    )
                )
                items.append(
                    ExtractedKnowledgeItem(
                        experience_id=_exp_id("exp_hyp"),
                        category=KnowledgeCategory.CONTRADICTORY_OUTCOME,
                        evidence_type=EvidenceType.POSSIBLE_EXPLANATION,
                        evidence_strength=EvidenceStrength.CONFLICTING,
                        title=f"Possible explanation for mixed {est_id} outcomes",
                        summary=(
                            f"Hypothesis: differing dataset missingness, scaling, or failure "
                            f"categories ({fail_entries[0][2].failure_category.value}) may explain "
                            f"why '{est_id}' behaved differently across historical runs."
                        ),
                        estimator_id=est_id,
                        supporting_run_ids=distinct_succ_runs,
                        supporting_experiment_ids=supp_exps,
                        contradictory_run_ids=distinct_fail_runs,
                        contradictory_experiment_ids=contra_exps,
                        support_count=len(distinct_succ_runs),
                        contradiction_count=len(distinct_fail_runs),
                        limitations=(
                            "Possible explanation / hypothesis only; requires validation on the "
                            "current task.",
                        ),
                    )
                )
            elif len(distinct_succ_runs) >= self._settings.e2_pattern_min_support:
                supp_exps = tuple(dict.fromkeys(e for _, e, _ in succ_entries))
                avg_val = sum(m.metric_value for _, _, m in succ_entries) / len(succ_entries)
                rep_met = succ_entries[0][2]
                items.append(
                    ExtractedKnowledgeItem(
                        experience_id=_exp_id("exp_pat"),
                        category=KnowledgeCategory.SUCCESSFUL_STRATEGY,
                        evidence_type=EvidenceType.RECURRING_PATTERN,
                        evidence_strength=EvidenceStrength.STRONG,
                        title=f"Recurring valid strategy: {est_id}",
                        summary=(
                            f"Estimator '{est_id}' produced valid results across "
                            f"{len(distinct_succ_runs)} historical runs (mean observed "
                            f"{rep_met.metric_name}={avg_val:.4f})."
                        ),
                        estimator_id=est_id,
                        observed_metric_name=rep_met.metric_name,
                        observed_metric_value=round(avg_val, 4),
                        observed_metric_direction=rep_met.direction,
                        evaluation_stage=rep_met.evaluation_stage,
                        evaluation_protocol=rep_met.evaluation_protocol,
                        split_identity=rep_met.split_identity,
                        supporting_run_ids=distinct_succ_runs,
                        supporting_experiment_ids=supp_exps,
                        support_count=len(distinct_succ_runs),
                        contradiction_count=0,
                        limitations=(
                            "Recurring historical correlation; applicability to the current "
                            "dataset must still be verified.",
                        ),
                    )
                )

        for prep_tuple, run_list in prep_counts.items():
            uniq_runs = tuple(dict.fromkeys(run_list))
            if len(uniq_runs) >= self._settings.e2_pattern_min_support:
                items.append(
                    ExtractedKnowledgeItem(
                        experience_id=_exp_id("exp_prep"),
                        category=KnowledgeCategory.PREPROCESSING_PATTERN,
                        evidence_type=EvidenceType.RECURRING_PATTERN,
                        evidence_strength=EvidenceStrength.MODERATE,
                        title="Recurring preprocessing sequence",
                        summary=(
                            f"Preprocessing steps {list(prep_tuple)} appeared across "
                            f"{len(uniq_runs)} relevant runs."
                        ),
                        preprocessing_steps=prep_tuple,
                        supporting_run_ids=uniq_runs,
                        supporting_experiment_ids=uniq_runs,
                        support_count=len(uniq_runs),
                        limitations=(
                            "Dataset schema compatibility must still be checked by P1/A2.",
                        ),
                    )
                )

        return tuple(items)

    def retrieve(self, query: ExperienceQuery) -> ExperienceRetrievalResult:
        """Retrieve, rank, and extract privacy-safe, pre-selection experience from E1."""
        if self._repo is None:
            return ExperienceRetrievalResult(
                status=RetrievalStatus.UNAVAILABLE,
                query_task_type=query.task_type,
                no_match_reason="E1 experiment repository is not configured or unavailable.",
                limitations=("No E1 repository available; fall back to normal planning.",),
                error=make_memory_error(
                    MemoryErrorCode.RETRIEVAL_UNAVAILABLE,
                    "Experiment repository is unavailable for E2 retrieval",
                    category=ErrorCategory.PERSISTENCE,
                    producer="E2",
                ),
            )

        try:
            paged = self._repo.list_runs(
                access_context=query.access_context,
                limit=200,
                offset=0,
            )
            bundles_by_run: dict[str, RunLineageBundle] = {}
            for run in paged.runs:
                bundles_by_run[run.run_id] = self._repo.get_run_lineage(
                    run.run_id,
                    access_context=query.access_context,
                    include_final_test=False,
                    verify_artifacts=True,
                )
        except MemoryError as exc:
            return ExperienceRetrievalResult(
                status=RetrievalStatus.UNAVAILABLE,
                query_task_type=query.task_type,
                no_match_reason=(
                    "E1 repository failed during retrieval; fallback to normal planning."
                ),
                limitations=("E1 query failure surfaced without fabricating experience.",),
                error=exc.error_info,
            )
        except (sqlite3.Error, OSError) as exc:
            return ExperienceRetrievalResult(
                status=RetrievalStatus.UNAVAILABLE,
                query_task_type=query.task_type,
                no_match_reason="E1 SQLite storage unavailable during retrieval.",
                limitations=("E1 storage outage surfaced without fabricating experience.",),
                error=make_memory_error(
                    MemoryErrorCode.RETRIEVAL_UNAVAILABLE,
                    f"E1 storage unavailable: {type(exc).__name__}",
                    category=ErrorCategory.PERSISTENCE,
                    producer="E2",
                ),
            )

        if not bundles_by_run:
            return ExperienceRetrievalResult(
                status=RetrievalStatus.NO_HISTORY,
                query_task_type=query.task_type,
                total_permitted_runs_scanned=0,
                no_match_reason="No permitted historical experiments exist in E1 yet.",
                limitations=("Zero prior experiments found for caller access scope.",),
            )

        scored_cases: list[RetrievedCase] = []
        for run_id, bundle in bundles_by_run.items():
            run = bundle.run
            (
                relevance,
                completeness,
                breakdown,
                matches,
                mismatches,
                caveats,
            ) = self._score_case(query, bundle)

            if relevance < self._settings.e2_min_relevance_threshold:
                continue

            # Strictly pre-selection metrics only.
            pre_metrics = tuple(
                CaseMetricSummary(
                    experiment_id=m.experiment_id,
                    candidate_id=m.candidate_id,
                    estimator_id=m.estimator_id,
                    metric_name=m.metric_name,
                    metric_value=m.metric_value,
                    direction=m.direction,
                    evaluation_stage=m.evaluation_stage,
                    split_identity=m.split_identity,
                    evaluation_protocol=m.evaluation_protocol,
                )
                for m in bundle.metrics
                if m.evaluation_stage != EvaluationStage.FINAL_TEST
            )
            failures = tuple(
                CaseFailureSummary(
                    failure_id=f.failure_id,
                    failure_category=f.failure_category,
                    estimator_id=f.estimator_id,
                    error_code=f.error_code,
                    diagnostic_summary=f.diagnostic_summary,
                )
                for f in bundle.failures
            )
            estimators = tuple(dict.fromkeys(t.estimator_id for t in bundle.trials))
            prep_steps = tuple(
                dict.fromkeys(s for t in bundle.trials for s in t.preprocessing_steps)
            )
            durations = [
                r.duration_seconds for r in bundle.resources if r.duration_seconds is not None
            ]
            total_dur = round(sum(durations), 4) if durations else None
            unavail_cnt = sum(
                1
                for a in bundle.artifacts
                if a.availability_state != ArtifactAvailabilityState.AVAILABLE
            )
            src_exps = tuple(dict.fromkeys(t.experiment_id for t in bundle.trials))

            outcome_kind = _classify_outcome_kind(run, bundle)
            rationale = (
                f"Structured relevance={relevance:.3f} (completeness={completeness:.2f}, "
                f"outcome={outcome_kind}); matches={len(matches)}, mismatches={len(mismatches)}."
            )
            scored_cases.append(
                RetrievedCase(
                    run_id=run_id,
                    task_type=run.task_type,
                    lifecycle_status=run.lifecycle_status,
                    outcome_kind=outcome_kind,
                    dataset_id=run.dataset_descriptor.dataset_id,
                    dataset_version=run.dataset_descriptor.dataset_version,
                    dataset_reference_available=run.dataset_reference_available,
                    privacy_scope=run.privacy_scope,
                    relevance_score=relevance,
                    evidence_completeness=completeness,
                    compatibility_breakdown=breakdown,
                    matches=matches,
                    mismatches=mismatches,
                    caveats=caveats,
                    relevance_rationale=rationale,
                    estimators_tried=estimators,
                    preprocessing_steps=prep_steps,
                    pre_selection_metrics=pre_metrics,
                    failures=failures,
                    measured_duration_seconds=total_dur,
                    artifact_refs=bundle.artifacts,
                    unavailable_artifact_count=unavail_cnt,
                    source_experiment_ids=src_exps,
                )
            )

        if not scored_cases:
            return ExperienceRetrievalResult(
                status=RetrievalStatus.NO_RELEVANT_MATCH,
                query_task_type=query.task_type,
                total_permitted_runs_scanned=len(bundles_by_run),
                no_match_reason=(
                    f"Scanned {len(bundles_by_run)} permitted run(s), but none met minimum "
                    "structured compatibility threshold "
                    f"({self._settings.e2_min_relevance_threshold:.2f})."
                ),
                limitations=("No compatible historical cases; use from-scratch planning.",),
            )

        scored_cases.sort(
            key=lambda c: (-c.relevance_score, -c.evidence_completeness, c.run_id)
        )
        max_cases = min(
            (
                query.max_cases
                if query.max_cases is not None
                else self._settings.e2_max_retrieved_cases
            ),
            self._settings.e2_max_retrieved_cases,
        )
        bounded_cases = tuple(scored_cases[:max_cases])
        weak_only = all(
            c.relevance_score < self._settings.e2_weak_match_ceiling for c in bounded_cases
        )
        knowledge_items = self._extract_knowledge(
            cases=bounded_cases,
            bundles_by_run=bundles_by_run,
        )

        return ExperienceRetrievalResult(
            status=RetrievalStatus.WEAK_MATCH if weak_only else RetrievalStatus.MATCHED,
            query_task_type=query.task_type,
            total_permitted_runs_scanned=len(bundles_by_run),
            cases=bounded_cases,
            knowledge_items=knowledge_items,
            weak_match_only=weak_only,
            no_match_reason=(
                "Only weak structural matches found; treat extracted hints with caution."
                if weak_only
                else None
            ),
            limitations=tuple(
                dict.fromkeys(cav for c in bounded_cases for cav in c.caveats)
            ),
        )
