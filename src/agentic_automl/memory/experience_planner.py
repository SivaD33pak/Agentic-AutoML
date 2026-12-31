"""E3.1–E3.4 Experience-Aware Planning Integration, Applicability & Ablation Controls."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from agentic_automl.agents.plan_schemas import (
    ExperienceAdvisoryRef,
    ExperimentPlan,
    PlanConstraints,
)
from agentic_automl.data import DatasetProfile
from agentic_automl.memory.planning_schemas import (
    A2GenerationHint,
    A3PrioritizationSignal,
    A4RevisionContextSignal,
    ApplicabilityAssessment,
    ExperiencePlanningBundle,
    InfluenceLevel,
)
from agentic_automl.memory.repository import ExperimentRepository
from agentic_automl.memory.retrieval import ExperienceRetriever
from agentic_automl.memory.retrieval_schemas import (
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
    EvaluationStage,
    ExperienceInfluenceRecord,
    InfluenceDecision,
    MemoryAccessContext,
    MemoryPrivacyScope,
    SafeDatasetDescriptor,
)
from agentic_automl.memory.settings import MemorySettings
from agentic_automl.pipelines import ComponentRegistry, PipelineTaskType, get_default_registry


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def _task_to_pipeline_task(task_type: str) -> PipelineTaskType | None:
    low = task_type.lower()
    if low == "binary_classification":
        return PipelineTaskType.BINARY_CLASSIFICATION
    if low == "multiclass_classification":
        return PipelineTaskType.MULTICLASS_CLASSIFICATION
    if low == "regression":
        return PipelineTaskType.REGRESSION
    return None


def compute_a3_signal_deltas(
    plans: Sequence[ExperimentPlan],
    a3_signals: Sequence[A3PrioritizationSignal],
) -> dict[str, float]:
    """Map E3 A3PrioritizationSignals onto bounded plan priority deltas for A3."""
    if not plans or not a3_signals:
        return {}
    by_est: dict[str, float] = {}
    for sig in a3_signals:
        if sig.influence_level == InfluenceLevel.IGNORE:
            continue
        cur = by_est.get(sig.estimator_id, 0.0)
        by_est[sig.estimator_id] = max(-0.08, min(0.08, cur + sig.suggested_priority_delta))

    deltas: dict[str, float] = {}
    for plan in plans:
        est_id = plan.model.estimator.component_id
        if est_id in by_est:
            deltas[plan.plan_id] = round(by_est[est_id], 4)
    return deltas


class ExperienceAwarePlanner:
    """E3 bounded guidance layer translating E2 experience into A2/A3/A4 signals."""

    def __init__(
        self,
        *,
        retriever: ExperienceRetriever | None = None,
        repository: ExperimentRepository | None = None,
        settings: MemorySettings | None = None,
        registry: ComponentRegistry | None = None,
    ) -> None:
        self._settings = settings if settings is not None else MemorySettings()
        self._repo = repository
        self._retriever = (
            retriever
            if retriever is not None
            else (
                ExperienceRetriever(repository, settings=self._settings)
                if repository is not None
                else None
            )
        )
        self._registry = registry if registry is not None else get_default_registry()

    def _is_item_privacy_permitted(
        self,
        item: ExtractedKnowledgeItem,
        case_map: dict[str, RetrievedCase],
        access_context: MemoryAccessContext,
    ) -> bool:
        if item.evaluation_stage == EvaluationStage.FINAL_TEST:
            return False
        if item.privacy_scope == MemoryPrivacyScope.PRIVATE:
            return True
        if item.privacy_scope == MemoryPrivacyScope.SHARED_SANITIZED:
            # Shared items must have verified D4 sanitization when crossing scope boundaries.
            if not access_context.allow_shared and all(
                case_map[rid].privacy_scope == MemoryPrivacyScope.SHARED_SANITIZED
                for rid in item.supporting_run_ids
                if rid in case_map
            ):
                return item.sanitized_verified
            return True
        return False

    def assess_applicability(
        self,
        item: ExtractedKnowledgeItem,
        *,
        case_map: dict[str, RetrievedCase],
        task_type: str,
        descriptor: SafeDatasetDescriptor,
        primary_metric: str | None = None,
        validation_protocol: str | None = None,
        constraints: PlanConstraints | None = None,
        max_budget_seconds: float | None = None,
    ) -> ApplicabilityAssessment:
        """E3.1 transparent multi-dimension applicability assessment."""
        matches: list[str] = []
        differences: list[str] = []
        caveats: list[str] = list(item.limitations)

        # 1. Task compatibility
        if not item.applicable_task_types:
            task_ok = True
        else:
            task_ok = any(t.lower() == task_type.lower() for t in item.applicable_task_types) or (
                "classification" in task_type.lower()
                and any("classification" in t.lower() for t in item.applicable_task_types)
            )
        if task_ok:
            matches.append(f"Task compatible with '{task_type}'")
        else:
            differences.append(
                f"Task mismatch: historical={item.applicable_task_types}, current={task_type}"
            )

        # 2. Dataset compatibility from supporting retrieved cases
        supp_cases = [case_map[rid] for rid in item.supporting_run_ids if rid in case_map]
        avg_rel = (
            sum(c.relevance_score for c in supp_cases) / len(supp_cases)
            if supp_cases
            else 0.40
        )
        dataset_ok = avg_rel >= self._settings.e2_min_relevance_threshold
        for sc in supp_cases[:2]:
            matches.extend(sc.matches[:2])
            differences.extend(sc.mismatches[:2])

        # 3. Pipeline / estimator compatibility with P1 allowlist & user constraints
        p1_task = _task_to_pipeline_task(task_type)
        pipe_ok = True
        if item.estimator_id is not None:
            if not self._registry.has(item.estimator_id):
                pipe_ok = False
                differences.append(f"Estimator '{item.estimator_id}' is not in P1 registry")
            else:
                comp = self._registry.get(item.estimator_id)
                if p1_task is not None and p1_task not in comp.supported_tasks:
                    pipe_ok = False
                    differences.append(
                        f"Estimator '{item.estimator_id}' does not support '{p1_task.value}'"
                    )
                else:
                    matches.append(f"Estimator '{item.estimator_id}' is allowlisted in P1")

        for step_id in item.preprocessing_steps:
            if not self._registry.has(step_id):
                pipe_ok = False
                differences.append(f"Preprocessing step '{step_id}' is not in P1 registry")

        # 4. Constraints compatibility
        constraint_ok = True
        if constraints is not None and item.estimator_id is not None:
            if (
                constraints.allowed_estimators
                and item.estimator_id not in constraints.allowed_estimators
            ):
                constraint_ok = False
                differences.append(
                    f"Estimator '{item.estimator_id}' excluded by allowed_estimators"
                )
            if item.estimator_id in constraints.forbidden_estimators:
                constraint_ok = False
                differences.append(
                    f"Estimator '{item.estimator_id}' excluded by forbidden_estimators"
                )

        # 5. Evaluation compatibility
        eval_ok = True
        if (
            primary_metric
            and item.observed_metric_name
            and primary_metric.lower() != item.observed_metric_name.lower()
        ):
            eval_ok = False
            differences.append(
                f"Metric mismatch ({item.observed_metric_name} vs {primary_metric})"
            )
        if (
            validation_protocol
            and item.evaluation_protocol
            and validation_protocol.lower() != item.evaluation_protocol.lower()
        ):
            differences.append(
                f"Validation protocol differs ({item.evaluation_protocol} vs {validation_protocol})"
            )

        # 6. Resource compatibility
        res_ok = True
        if (
            max_budget_seconds is not None
            and item.measured_duration_seconds is not None
            and item.measured_duration_seconds > max_budget_seconds
        ):
            res_ok = False
            differences.append(
                f"Historical duration ({item.measured_duration_seconds:.2f}s) exceeds budget "
                f"({max_budget_seconds:.2f}s)"
            )

        # 7. Evidence quality & contradictions
        has_conflict = (
            item.evidence_strength == EvidenceStrength.CONFLICTING
            or item.contradiction_count > 0
        )
        ev_ok = bool(item.supporting_experiment_ids) and (
            item.evidence_type != EvidenceType.POSSIBLE_EXPLANATION
        )
        if has_conflict:
            caveats.append("Conflicting historical outcomes reduce confidence; keep alternatives.")

        # Aggregate transparent applicability score
        raw_score = avg_rel
        if not task_ok or not pipe_ok or not constraint_ok:
            raw_score = 0.0
        else:
            if not eval_ok:
                raw_score *= 0.85
            if not res_ok:
                raw_score *= 0.70
            if item.evidence_strength == EvidenceStrength.STRONG and item.support_count >= 2:
                raw_score = min(1.0, raw_score + 0.08)
            elif item.evidence_strength == EvidenceStrength.WEAK:
                raw_score *= 0.75
            if has_conflict:
                raw_score *= 0.75
            if descriptor.row_count >= 50_000 and item.estimator_id in {"clf_svc", "reg_svr"}:
                raw_score *= 0.65
                differences.append("Large dataset row count reduces kernel SVM scalability")

        app_score = round(max(0.0, min(1.0, raw_score)), 4)
        conf = round(
            app_score * (0.65 if (has_conflict or item.support_count <= 1) else 0.95),
            4,
        )

        # Bounded influence rules:
        # - Incompatible/rejected -> IGNORE
        # - Single success or conflicting -> capped at CAUTIOUS
        # - Strong multi-case non-conflicting match -> STRONG
        if (
            not (task_ok and dataset_ok and pipe_ok and constraint_ok and ev_ok)
            or app_score < self._settings.e3_cautious_applicability_threshold
        ):
            level = InfluenceLevel.IGNORE
        elif (
            not has_conflict
            and eval_ok
            and res_ok
            and item.evidence_type == EvidenceType.RECURRING_PATTERN
            and item.support_count >= self._settings.e2_pattern_min_support
            and app_score >= self._settings.e3_strong_applicability_threshold
        ):
            level = InfluenceLevel.STRONG
        else:
            level = InfluenceLevel.CAUTIOUS

        rationale = (
            f"Applicability={app_score:.3f}, confidence={conf:.3f}, influence={level.value}; "
            f"matches={len(matches)}, differences={len(differences)}, conflict={has_conflict}."
        )
        return ApplicabilityAssessment(
            experience_id=item.experience_id,
            source_experiment_ids=item.supporting_experiment_ids,
            task_compatible=task_ok,
            dataset_compatible=dataset_ok,
            pipeline_compatible=pipe_ok,
            evaluation_compatible=eval_ok,
            constraint_compatible=constraint_ok,
            resource_compatible=res_ok,
            evidence_quality_ok=ev_ok,
            has_conflict=has_conflict,
            applicability_score=app_score,
            confidence=conf,
            recommended_influence=level,
            matches=tuple(dict.fromkeys(matches)),
            differences=tuple(dict.fromkeys(differences)),
            caveats=tuple(dict.fromkeys(caveats)),
            rationale=rationale[:512],
        )

    def build_planning_bundle(
        self,
        *,
        run_id: str,
        task_type: str,
        dataset_profile: DatasetProfile,
        access_context: MemoryAccessContext | None = None,
        primary_metric: str | None = None,
        validation_protocol: str | None = None,
        constraints: PlanConstraints | None = None,
        max_budget_seconds: float | None = None,
        disable_memory_influence: bool = False,
    ) -> ExperiencePlanningBundle:
        """Build bounded, traceable E3 guidance for A2, A3, and A4 (supports ablation mode)."""
        if disable_memory_influence or not self._settings.e3_enable_experience_planning:
            trace = ExperienceInfluenceRecord(
                trace_id=_id("trc"),
                run_id=run_id,
                experience_id="memory_ablation_off",
                source_experiment_ids=(),
                target_component="E3",
                decision=InfluenceDecision.IGNORED,
                influence_level=InfluenceLevel.IGNORE.value,
                reason="Experience-aware planning disabled for controlled ablation baseline.",
                ablation_memory_disabled=True,
            )
            return ExperiencePlanningBundle(
                run_id=run_id,
                memory_mode="ablation_disabled",
                ablation_disabled=True,
                preserve_extra_exploration=True,
                influence_traces=(trace,),
                limitations=("Memory influence disabled (ablation mode); planning from scratch.",),
            )

        if self._retriever is None:
            trace = ExperienceInfluenceRecord(
                trace_id=_id("trc"),
                run_id=run_id,
                experience_id="memory_unavailable",
                source_experiment_ids=(),
                target_component="E3",
                decision=InfluenceDecision.IGNORED,
                influence_level=InfluenceLevel.IGNORE.value,
                reason="E2 retriever is unavailable; falling back safely to normal planning.",
                ablation_memory_disabled=False,
            )
            return ExperiencePlanningBundle(
                run_id=run_id,
                memory_mode="fallback_unavailable",
                ablation_disabled=False,
                preserve_extra_exploration=True,
                retrieval_status=RetrievalStatus.UNAVAILABLE,
                influence_traces=(trace,),
                limitations=("E2 retriever unavailable; normal non-memory planning active.",),
            )

        ctx = access_context if access_context is not None else MemoryAccessContext()
        descriptor = SafeDatasetDescriptor.from_dataset_profile(dataset_profile)
        query = ExperienceQuery(
            task_type=task_type,
            dataset_descriptor=descriptor,
            primary_metric=primary_metric,
            validation_protocol=validation_protocol,
            max_budget_seconds=max_budget_seconds,
            access_context=ctx,
        )
        retrieval: ExperienceRetrievalResult = self._retriever.retrieve(query)

        if retrieval.status == RetrievalStatus.UNAVAILABLE:
            return ExperiencePlanningBundle(
                run_id=run_id,
                memory_mode="fallback_unavailable",
                ablation_disabled=False,
                preserve_extra_exploration=True,
                retrieval_status=retrieval.status,
                influence_traces=(
                    ExperienceInfluenceRecord(
                        trace_id=_id("trc"),
                        run_id=run_id,
                        experience_id="e2_outage",
                        target_component="E3",
                        decision=InfluenceDecision.IGNORED,
                        influence_level=InfluenceLevel.IGNORE.value,
                        reason=retrieval.no_match_reason or "E2 retrieval unavailable.",
                    ),
                ),
                limitations=retrieval.limitations,
            )

        if retrieval.status in {RetrievalStatus.NO_HISTORY, RetrievalStatus.NO_RELEVANT_MATCH}:
            mode = (
                "fallback_no_history"
                if retrieval.status == RetrievalStatus.NO_HISTORY
                else "fallback_no_match"
            )
            return ExperiencePlanningBundle(
                run_id=run_id,
                memory_mode=mode,
                ablation_disabled=False,
                preserve_extra_exploration=True,
                retrieval_status=retrieval.status,
                influence_traces=(
                    ExperienceInfluenceRecord(
                        trace_id=_id("trc"),
                        run_id=run_id,
                        experience_id="no_relevant_history",
                        target_component="E3",
                        decision=InfluenceDecision.IGNORED,
                        influence_level=InfluenceLevel.IGNORE.value,
                        reason=retrieval.no_match_reason or "No applicable historical cases.",
                    ),
                ),
                limitations=retrieval.limitations,
            )

        case_map = {c.run_id: c for c in retrieval.cases}
        assessments: list[ApplicabilityAssessment] = []
        a2_hints: list[A2GenerationHint] = []
        a3_signals: list[A3PrioritizationSignal] = []
        a4_signals: list[A4RevisionContextSignal] = []
        traces: list[ExperienceInfluenceRecord] = []

        est_success_cnt: dict[str, int] = {}
        est_failure_cnt: dict[str, int] = {}
        est_durations: dict[str, list[float]] = {}
        for case in retrieval.cases:
            for met in case.pre_selection_metrics:
                if met.estimator_id and met.evaluation_stage in {
                    EvaluationStage.VALIDATION,
                    EvaluationStage.CROSS_VALIDATION,
                }:
                    est_success_cnt[met.estimator_id] = (
                        est_success_cnt.get(met.estimator_id, 0) + 1
                    )
            for fail in case.failures:
                if fail.estimator_id:
                    est_failure_cnt[fail.estimator_id] = (
                        est_failure_cnt.get(fail.estimator_id, 0) + 1
                    )
            if case.measured_duration_seconds is not None:
                for est_id in case.estimators_tried:
                    est_durations.setdefault(est_id, []).append(case.measured_duration_seconds)

        for item in retrieval.knowledge_items:
            if not self._is_item_privacy_permitted(item, case_map, ctx):
                traces.append(
                    ExperienceInfluenceRecord(
                        trace_id=_id("trc"),
                        run_id=run_id,
                        experience_id=item.experience_id,
                        source_experiment_ids=item.supporting_experiment_ids,
                        target_component="E3",
                        decision=InfluenceDecision.IGNORED,
                        influence_level=InfluenceLevel.IGNORE.value,
                        reason="Excluded by D4 privacy or final-test separation guard.",
                    )
                )
                continue

            if (
                not self._settings.e3_include_failure_knowledge
                and item.category
                in {KnowledgeCategory.FAILURE_CAUTION, KnowledgeCategory.CONTRADICTORY_OUTCOME}
            ):
                traces.append(
                    ExperienceInfluenceRecord(
                        trace_id=_id("trc"),
                        run_id=run_id,
                        experience_id=item.experience_id,
                        source_experiment_ids=item.supporting_experiment_ids,
                        target_component="E3",
                        decision=InfluenceDecision.IGNORED,
                        influence_level=InfluenceLevel.IGNORE.value,
                        reason="Failure knowledge excluded by configuration (success-only mode).",
                    )
                )
                continue

            app = self.assess_applicability(
                item,
                case_map=case_map,
                task_type=task_type,
                descriptor=descriptor,
                primary_metric=primary_metric,
                validation_protocol=validation_protocol,
                constraints=constraints,
                max_budget_seconds=max_budget_seconds,
            )
            assessments.append(app)

            if app.recommended_influence == InfluenceLevel.IGNORE:
                traces.append(
                    ExperienceInfluenceRecord(
                        trace_id=_id("trc"),
                        run_id=run_id,
                        experience_id=item.experience_id,
                        source_experiment_ids=item.supporting_experiment_ids,
                        target_component="E3",
                        decision=InfluenceDecision.IGNORED,
                        influence_level=InfluenceLevel.IGNORE.value,
                        reason=app.rationale,
                    )
                )
                continue

            decision = (
                InfluenceDecision.ACCEPTED
                if app.recommended_influence == InfluenceLevel.STRONG
                else (
                    InfluenceDecision.DOWN_WEIGHTED
                    if app.has_conflict
                    else InfluenceDecision.ADAPTED
                )
            )

            # E3.2 A2 generation hints
            if (
                self._settings.e3_enable_generation_hints
                and len(a2_hints) < self._settings.e3_max_hints_for_a2
            ):
                if item.category == KnowledgeCategory.SUCCESSFUL_STRATEGY and item.estimator_id:
                    a2_hints.append(
                        A2GenerationHint(
                            hint_id=_id("hint"),
                            experience_id=item.experience_id,
                            source_experiment_ids=item.supporting_experiment_ids,
                            hint_kind="strategy_seed",
                            estimator_id=item.estimator_id,
                            model_family=item.model_family,
                            preprocessing_steps=item.preprocessing_steps,
                            hyperparameters=dict(item.hyperparameters),
                            influence_level=app.recommended_influence,
                            applicability_score=app.applicability_score,
                            rationale=item.summary[:512],
                            caveats=app.caveats,
                        )
                    )
                    traces.append(
                        ExperienceInfluenceRecord(
                            trace_id=_id("trc"),
                            run_id=run_id,
                            experience_id=item.experience_id,
                            source_experiment_ids=item.supporting_experiment_ids,
                            target_component="A2",
                            decision=decision,
                            influence_level=app.recommended_influence.value,
                            reason=app.rationale,
                        )
                    )
                elif item.category == KnowledgeCategory.PREPROCESSING_PATTERN:
                    a2_hints.append(
                        A2GenerationHint(
                            hint_id=_id("hint"),
                            experience_id=item.experience_id,
                            source_experiment_ids=item.supporting_experiment_ids,
                            hint_kind="preprocessing_hint",
                            preprocessing_steps=item.preprocessing_steps,
                            influence_level=app.recommended_influence,
                            applicability_score=app.applicability_score,
                            rationale=item.summary[:512],
                            caveats=app.caveats,
                        )
                    )
                    traces.append(
                        ExperienceInfluenceRecord(
                            trace_id=_id("trc"),
                            run_id=run_id,
                            experience_id=item.experience_id,
                            source_experiment_ids=item.supporting_experiment_ids,
                            target_component="A2",
                            decision=decision,
                            influence_level=app.recommended_influence.value,
                            reason=app.rationale,
                        )
                    )
                elif item.category == KnowledgeCategory.FAILURE_CAUTION:
                    a2_hints.append(
                        A2GenerationHint(
                            hint_id=_id("hint"),
                            experience_id=item.experience_id,
                            source_experiment_ids=item.supporting_experiment_ids,
                            hint_kind="failure_caution",
                            estimator_id=item.estimator_id,
                            influence_level=InfluenceLevel.CAUTIOUS,
                            applicability_score=app.applicability_score,
                            rationale=item.summary[:512],
                            caveats=app.caveats,
                        )
                    )
                    traces.append(
                        ExperienceInfluenceRecord(
                            trace_id=_id("trc"),
                            run_id=run_id,
                            experience_id=item.experience_id,
                            source_experiment_ids=item.supporting_experiment_ids,
                            target_component="A2",
                            decision=InfluenceDecision.ADAPTED,
                            influence_level=InfluenceLevel.CAUTIOUS.value,
                            reason="Failure caution delivered to A2 without banning estimator.",
                        )
                    )

            # E3.3 A3 prioritization signals (one per distinct estimator)
            if (
                self._settings.e3_enable_prioritization_signals
                and item.estimator_id is not None
                and len(a3_signals) < self._settings.e3_max_signals_for_a3
                and not any(s.estimator_id == item.estimator_id for s in a3_signals)
            ):
                s_cnt = est_success_cnt.get(item.estimator_id, 0)
                f_cnt = est_failure_cnt.get(item.estimator_id, 0)
                risk = round(f_cnt / max(1, s_cnt + f_cnt), 4)
                base_delta = 0.0
                if item.category == KnowledgeCategory.SUCCESSFUL_STRATEGY:
                    base_delta = (
                        0.06 if app.recommended_influence == InfluenceLevel.STRONG else 0.03
                    )
                elif item.category == KnowledgeCategory.FAILURE_CAUTION:
                    base_delta = -0.04
                elif item.category == KnowledgeCategory.CONTRADICTORY_OUTCOME:
                    base_delta = 0.01
                delta = round(max(-0.08, min(0.08, base_delta * (1.0 - 0.5 * risk))), 4)
                durs = est_durations.get(item.estimator_id, [])
                mean_dur = round(sum(durs) / len(durs), 3) if durs else None
                a3_signals.append(
                    A3PrioritizationSignal(
                        signal_id=_id("sig"),
                        experience_id=item.experience_id,
                        source_experiment_ids=item.supporting_experiment_ids,
                        estimator_id=item.estimator_id,
                        model_family=item.model_family,
                        relevance_score=app.applicability_score,
                        risk_score=risk,
                        prior_success_count=s_cnt,
                        prior_failure_count=f_cnt,
                        observed_duration_seconds=mean_dur,
                        evidence_strength=item.evidence_strength,
                        influence_level=app.recommended_influence,
                        suggested_priority_delta=delta,
                        preserve_alternatives=True,
                        caveats=app.caveats,
                    )
                )
                traces.append(
                    ExperienceInfluenceRecord(
                        trace_id=_id("trc"),
                        run_id=run_id,
                        experience_id=item.experience_id,
                        source_experiment_ids=item.supporting_experiment_ids,
                        target_component="A3",
                        decision=decision,
                        influence_level=app.recommended_influence.value,
                        reason=f"Bounded A3 priority signal (delta={delta:+.4f}, risk={risk:.2f}).",
                    )
                )

            # E3.3 A4 revision historical context signals
            if item.category in {
                KnowledgeCategory.FAILURE_CAUTION,
                KnowledgeCategory.CONTRADICTORY_OUTCOME,
            }:
                p1_task = _task_to_pipeline_task(task_type)
                alts = (
                    tuple(
                        e.component_id
                        for e in self._registry.list_estimators(p1_task)
                        if e.component_id != item.estimator_id
                    )[:3]
                    if p1_task is not None
                    else ()
                )
                a4_signals.append(
                    A4RevisionContextSignal(
                        signal_id=_id("a4sig"),
                        experience_id=item.experience_id,
                        source_experiment_ids=item.supporting_experiment_ids,
                        estimator_id=item.estimator_id,
                        failure_category=item.failure_category,
                        suggested_alternatives=alts,
                        caution_note=item.summary[:512],
                        influence_level=InfluenceLevel.CAUTIOUS,
                    )
                )
                traces.append(
                    ExperienceInfluenceRecord(
                        trace_id=_id("trc"),
                        run_id=run_id,
                        experience_id=item.experience_id,
                        source_experiment_ids=item.supporting_experiment_ids,
                        target_component="A4",
                        decision=InfluenceDecision.ADAPTED,
                        influence_level=InfluenceLevel.CAUTIOUS.value,
                        reason="Historical caution context prepared for A4 revision if needed.",
                    )
                )

        # Always retain an explicit alternative/exploration cue when hints exist.
        if self._settings.e3_enable_generation_hints and a2_hints:
            p1_task = _task_to_pipeline_task(task_type)
            tried_ests = {h.estimator_id for h in a2_hints if h.estimator_id}
            unexplored = (
                [
                    e.component_id
                    for e in self._registry.list_estimators(p1_task)
                    if e.component_id not in tried_ests
                ]
                if p1_task is not None
                else []
            )
            if unexplored and len(a2_hints) < self._settings.e3_max_hints_for_a2:
                a2_hints.append(
                    A2GenerationHint(
                        hint_id=_id("hint"),
                        experience_id="exp_explore_alt",
                        source_experiment_ids=(),
                        hint_kind="alternative_exploration",
                        estimator_id=unexplored[0],
                        influence_level=InfluenceLevel.CAUTIOUS,
                        applicability_score=0.50,
                        rationale=(
                            f"Preserve exploration with untested allowlisted option "
                            f"'{unexplored[0]}' alongside historical candidates."
                        ),
                        caveats=("Exploration hint; not backed by prior run metrics.",),
                    )
                )

        advisory_refs: tuple[ExperienceAdvisoryRef, ...] = tuple(
            h.to_a2_advisory_ref() for h in a2_hints
        )
        preserve_exploration = retrieval.weak_match_only or any(
            a.has_conflict for a in assessments
        ) or not a2_hints

        return ExperiencePlanningBundle(
            run_id=run_id,
            memory_mode="active",
            ablation_disabled=False,
            preserve_extra_exploration=preserve_exploration,
            retrieval_status=retrieval.status,
            applicability_assessments=tuple(assessments),
            a2_hints=tuple(a2_hints),
            a2_advisory_refs=advisory_refs,
            a3_signals=tuple(a3_signals),
            a4_revision_signals=tuple(a4_signals),
            influence_traces=tuple(traces),
            limitations=retrieval.limitations,
        )

    def persist_influence_traces(
        self,
        bundle: ExperiencePlanningBundle,
        *,
        plan_id: str | None = None,
        candidate_id: str | None = None,
    ) -> tuple[ExperienceInfluenceRecord, ...]:
        """Persist E3.4 influence traceability records into E1 when repository is available."""
        if self._repo is None:
            return ()
        persisted: list[ExperienceInfluenceRecord] = []
        for trace in bundle.influence_traces:
            updated = trace.model_copy(
                update={
                    "trace_id": _id("trc"),
                    "plan_id": plan_id if plan_id is not None else trace.plan_id,
                    "candidate_id": (
                        candidate_id if candidate_id is not None else trace.candidate_id
                    ),
                }
            )
            persisted.append(self._repo.record_influence_trace(updated))
        return tuple(persisted)
