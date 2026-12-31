"""M3.2–M3.4 — Deterministic candidate selection, rationale, and sole final-test gate."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Sequence

from agentic_automl.contracts import (
    ContractMetadata,
    CorrelationId,
    DatasetReference,
    ErrorCategory,
    EventCategory,
    RunEvent,
    RunId,
)
from agentic_automl.data import DatasetProfile, TaskUnderstandingAssessment
from agentic_automl.evaluation.eligibility import EligibilityChecker, EvidenceCollector
from agentic_automl.evaluation.reliability_schemas import (
    DiagnosticStatus,
    ReliabilityAssessmentResult,
)
from agentic_automl.evaluation.selection_schemas import (
    CandidateEvidenceRecord,
    EligibilityStatus,
    RankedCandidateEntry,
    ReliabilityPolicyMode,
    SelectionError,
    SelectionErrorCode,
    SelectionOutcomeStatus,
    SelectionPolicy,
    SelectionRecord,
    TieBreakerRule,
    make_selection_error,
)
from agentic_automl.hpo import HPOSummaryResult
from agentic_automl.pipelines import PipelineSpecification, PipelineTaskType
from agentic_automl.sandbox import SandboxExecutionPolicy
from agentic_automl.training import (
    EvaluationScope,
    FinalTestAuthorizationToken,
    MetricDirection,
    SplitConfig,
    TrainingController,
    TrainingJobRequest,
    TrainingResult,
    compute_authorization_signature,
)

_RELIABILITY_RANK = {
    DiagnosticStatus.PASSED: 0,
    DiagnosticStatus.WARNING: 1,
    DiagnosticStatus.INCONCLUSIVE: 2,
    DiagnosticStatus.UNSUPPORTED: 3,
    DiagnosticStatus.FAILED: 4,
    None: 5,
}


def _tie_key(cand: CandidateEvidenceRecord, rule: TieBreakerRule) -> tuple[float | int | str]:
    if rule == TieBreakerRule.LOWER_CV_STD:
        return (cand.cv_std if cand.cv_std is not None else float("inf"),)
    if rule == TieBreakerRule.BETTER_RELIABILITY:
        return (_RELIABILITY_RANK.get(cand.reliability_status, 5),)
    if rule == TieBreakerRule.LOWER_DURATION:
        return (cand.duration_seconds,)
    if rule == TieBreakerRule.SIMPLER_PIPELINE:
        return (cand.pipeline_complexity_steps,)
    return (cand.candidate_id,)


class ModelSelector:
    """Sole M3 authority for candidate comparison, selection locking, and final-test auth."""

    def __init__(
        self,
        collector: EvidenceCollector | None = None,
        eligibility_checker: EligibilityChecker | None = None,
    ) -> None:
        self._collector = collector if collector is not None else EvidenceCollector()
        self._checker = (
            eligibility_checker if eligibility_checker is not None else EligibilityChecker()
        )

    def compare_and_select(
        self,
        *,
        run_id: RunId,
        correlation_id: CorrelationId,
        dataset_reference: DatasetReference,
        task_type: PipelineTaskType,
        policy: SelectionPolicy,
        training_results: Sequence[TrainingResult] = (),
        hpo_summaries: Sequence[HPOSummaryResult] = (),
        pre_selection_reliability: Sequence[ReliabilityAssessmentResult] = (),
        expected_split_id: str | None = None,
    ) -> SelectionRecord:
        """Compare protocol-compatible candidates primary-metric-first and lock winner."""
        records = self._collector.collect(
            training_results=training_results,
            hpo_summaries=hpo_summaries,
            pre_selection_reliability=pre_selection_reliability,
        )
        selection_id = f"sel_{uuid.uuid4().hex[:12]}"
        if not records:
            return SelectionRecord(
                selection_record_id=selection_id,
                run_id=run_id,
                correlation_id=correlation_id,
                dataset_reference=dataset_reference,
                policy=policy,
                outcome_status=SelectionOutcomeStatus.NO_ELIGIBLE_CANDIDATES,
                selection_locked=False,
                selection_rationale="No candidate or trial training evidence was supplied to M3.",
                warnings=("No candidates available for selection.",),
            )

        eligible, decisions = self._checker.check(
            records,
            policy=policy,
            expected_dataset_reference=dataset_reference,
            expected_task_type=task_type,
            expected_split_id=expected_split_id,
        )

        ineligible_n = sum(1 for d in decisions if d.status != EligibilityStatus.ELIGIBLE)
        if not eligible:
            return SelectionRecord(
                selection_record_id=selection_id,
                run_id=run_id,
                correlation_id=correlation_id,
                dataset_reference=dataset_reference,
                policy=policy,
                outcome_status=SelectionOutcomeStatus.NO_ELIGIBLE_CANDIDATES,
                selection_locked=False,
                eligibility_decisions=decisions,
                selection_rationale=(
                    f"All {len(records)} candidate(s) were ineligible or incomplete under "
                    f"primary metric '{policy.primary_metric}'."
                ),
                warnings=(f"{ineligible_n} candidate(s) excluded by eligibility checks.",),
            )

        reverse = policy.direction == MetricDirection.MAXIMIZE
        sorted_primary = sorted(
            eligible,
            key=lambda c: c.primary_score if c.primary_score is not None else float("-inf"),
            reverse=reverse,
        )
        top_score = sorted_primary[0].primary_score
        assert top_score is not None
        tied_top = [
            c
            for c in sorted_primary
            if c.primary_score is not None
            and abs(c.primary_score - top_score) <= policy.tie_epsilon
        ]
        tie_detected = len(tied_top) > 1
        tie_breaker_used: TieBreakerRule | None = None

        if tie_detected and policy.require_non_tie_for_selection:
            table = tuple(
                RankedCandidateEntry(
                    rank=idx + 1,
                    candidate_id=c.candidate_id,
                    estimator_id=c.estimator_id,
                    pipeline_config_hash=c.pipeline_config_hash,
                    primary_metric=policy.primary_metric,
                    primary_score=float(c.primary_score or 0.0),
                    cv_std=c.cv_std,
                    duration_seconds=c.duration_seconds,
                    reliability_status=c.reliability_status,
                    is_baseline=c.is_baseline,
                    tied_with_top=(c in tied_top),
                )
                for idx, c in enumerate(sorted_primary)
            )
            return SelectionRecord(
                selection_record_id=selection_id,
                run_id=run_id,
                correlation_id=correlation_id,
                dataset_reference=dataset_reference,
                policy=policy,
                outcome_status=SelectionOutcomeStatus.INCONCLUSIVE,
                selection_locked=False,
                tie_detected=True,
                eligibility_decisions=decisions,
                comparison_table=table,
                selection_rationale=(
                    f"Top {len(tied_top)} candidates tied within epsilon={policy.tie_epsilon} "
                    f"at {policy.primary_metric}={top_score:.6f}; "
                    "policy marked selection inconclusive."
                ),
                warnings=("Inconclusive selection due to tied primary metric.",),
            )

        winner = sorted_primary[0]
        if tie_detected and policy.tie_breakers:
            remaining = list(tied_top)
            for rule in policy.tie_breakers:
                remaining.sort(key=lambda c, r=rule: _tie_key(c, r))
                best_k = _tie_key(remaining[0], rule)
                narrowed = [c for c in remaining if _tie_key(c, rule) == best_k]
                if len(narrowed) < len(remaining):
                    tie_breaker_used = rule
                    remaining = narrowed
                if len(remaining) == 1:
                    break
            winner = remaining[0]
            # Order tied_top ahead of non-tied candidates in comparison table.
            ordered_rest = [c for c in sorted_primary if c is not winner]
            final_order = [winner, *ordered_rest]
        else:
            final_order = sorted_primary

        table = tuple(
            RankedCandidateEntry(
                rank=idx + 1,
                candidate_id=c.candidate_id,
                estimator_id=c.estimator_id,
                pipeline_config_hash=c.pipeline_config_hash,
                primary_metric=policy.primary_metric,
                primary_score=float(c.primary_score or 0.0),
                cv_std=c.cv_std,
                duration_seconds=c.duration_seconds,
                reliability_status=c.reliability_status,
                is_baseline=c.is_baseline,
                tied_with_top=(c in tied_top),
            )
            for idx, c in enumerate(final_order)
        )

        assert winner.metric_identity is not None
        auth_id = f"auth_{uuid.uuid4().hex[:12]}"
        sig = compute_authorization_signature(
            authorization_id=auth_id,
            run_id=run_id,
            selection_record_id=selection_id,
            candidate_id=winner.candidate_id,
            dataset_id=dataset_reference.dataset_id,
            dataset_version=dataset_reference.dataset_version,
            dataset_fingerprint_sha256=dataset_reference.fingerprint_sha256,
            pipeline_config_hash=winner.pipeline_config_hash,
            split_id=winner.metric_identity.split_id,
            issued_by="M3",
        )
        auth_token = FinalTestAuthorizationToken(
            authorization_id=auth_id,
            run_id=run_id,
            selection_record_id=selection_id,
            candidate_id=winner.candidate_id,
            dataset_id=dataset_reference.dataset_id,
            dataset_version=dataset_reference.dataset_version,
            dataset_fingerprint_sha256=dataset_reference.fingerprint_sha256,
            pipeline_config_hash=winner.pipeline_config_hash,
            split_id=winner.metric_identity.split_id,
            issued_by="M3",
            signature_sha256=sig,
        )

        rationale_parts = [
            f"Selected '{winner.candidate_id}' ({winner.estimator_id}) from {len(eligible)} "
            f"eligible candidate(s) ({ineligible_n} excluded) using primary metric "
            f"'{policy.primary_metric}' ({policy.direction.value}) = "
            f"{winner.primary_score:.6f}."
        ]
        if tie_detected:
            tb_label = tie_breaker_used.value if tie_breaker_used else "order"
            rationale_parts.append(
                f"Tie within epsilon={policy.tie_epsilon} resolved deterministically "
                f"via '{tb_label}'."
            )
        if policy.reliability_mode != ReliabilityPolicyMode.DISABLED:
            rel_txt = (
                winner.reliability_status.value
                if winner.reliability_status is not None
                else "not_assessed"
            )
            rationale_parts.append(
                f"Pre-selection M4 reliability mode='{policy.reliability_mode.value}' "
                f"(status='{rel_txt}'); M3 retained sole selection authority."
            )

        outcome = (
            SelectionOutcomeStatus.SELECTED_WITH_TIE_BREAKER
            if tie_detected
            else SelectionOutcomeStatus.SELECTED
        )
        event = RunEvent(
            metadata=ContractMetadata(schema_name="f3.run_event", producer="M3"),
            event_type="m3.selection.completed",
            category=EventCategory.EXPERIMENT,
            producer="M3",
            run_id=run_id,
            correlation_id=correlation_id,
            candidate_id=winner.candidate_id,
            experiment_id=winner.experiment_id,
            payload={
                "selection_record_id": selection_id,
                "outcome_status": outcome.value,
                "primary_metric": policy.primary_metric,
                "m3_approval_id": auth_id,
            },
        )
        return SelectionRecord(
            selection_record_id=selection_id,
            run_id=run_id,
            correlation_id=correlation_id,
            dataset_reference=dataset_reference,
            policy=policy,
            outcome_status=outcome,
            selection_locked=True,
            selected_candidate_id=winner.candidate_id,
            selected_experiment_id=winner.experiment_id,
            selected_estimator_id=winner.estimator_id,
            locked_config_hash=winner.pipeline_config_hash,
            tie_detected=tie_detected,
            tie_breaker_used=tie_breaker_used,
            eligibility_decisions=decisions,
            comparison_table=table,
            selection_rationale=" ".join(rationale_parts),
            final_test_authorization=auth_token,
            events=(event,),
        )

    def authorize_and_run_final_test(
        self,
        selection_record: SelectionRecord,
        *,
        selected_spec: PipelineSpecification,
        training_controller: TrainingController,
        dataset_profile: DatasetProfile,
        task_assessment: TaskUnderstandingAssessment,
        dataset_relative_path: str,
        split_config: SplitConfig | None = None,
        random_seed: int = 42,
        policy: SandboxExecutionPolicy | None = None,
        cancel_event: threading.Event | None = None,
    ) -> SelectionRecord:
        """Sole M3->M1 final-test trigger; locks result and forbids reopening selection."""
        if selection_record.final_test_completed:
            raise SelectionError(
                make_selection_error(
                    SelectionErrorCode.SELECTION_LOCKED,
                    "Final-test evaluation already completed; M3 selection cannot be reopened",
                    category=ErrorCategory.VALIDATION,
                )
            )
        if (
            not selection_record.selection_locked
            or selection_record.selected_candidate_id is None
            or selection_record.final_test_authorization is None
            or selection_record.selected_experiment_id is None
        ):
            raise SelectionError(
                make_selection_error(
                    SelectionErrorCode.NO_ELIGIBLE_CANDIDATES,
                    "Cannot authorize final test without a locked M3 SelectionRecord",
                    category=ErrorCategory.VALIDATION,
                )
            )
        if selected_spec.candidate_id != selection_record.selected_candidate_id:
            raise SelectionError(
                make_selection_error(
                    SelectionErrorCode.PROTOCOL_MISMATCH,
                    "Supplied PipelineSpecification candidate_id does not match locked selection",
                    category=ErrorCategory.VALIDATION,
                )
            )

        job = TrainingJobRequest(
            run_id=selection_record.run_id,
            experiment_id=selection_record.selected_experiment_id,
            candidate_id=selection_record.selected_candidate_id,
            correlation_id=selection_record.correlation_id,
            spec=selected_spec,
            dataset_reference=selection_record.dataset_reference,
            target_column=selected_spec.target_column,
            task_type=selected_spec.task_type,
            primary_metric=selection_record.policy.primary_metric,
            evaluation_scope=EvaluationScope.FINAL_TEST,
            split_config=split_config if split_config is not None else SplitConfig(),
            random_seed=random_seed,
            final_test_authorization=selection_record.final_test_authorization,
        )
        envelope = training_controller.execute_job(
            job,
            dataset_profile=dataset_profile,
            task_assessment=task_assessment,
            dataset_relative_path=dataset_relative_path,
            policy=policy,
            cancel_event=cancel_event,
        )
        final_res = envelope.final_test_result
        if final_res is None:
            raise SelectionError(
                make_selection_error(
                    SelectionErrorCode.FINAL_TEST_FAILED,
                    "M1 did not return FinalTestEvaluationResult",
                    category=ErrorCategory.EXECUTION,
                )
            )
        auth_event = RunEvent(
            metadata=ContractMetadata(schema_name="f3.run_event", producer="M3"),
            event_type="m3.final_test.authorized_completed",
            category=EventCategory.EXPERIMENT,
            producer="M3",
            run_id=selection_record.run_id,
            correlation_id=selection_record.correlation_id,
            candidate_id=selection_record.selected_candidate_id,
            experiment_id=selection_record.selected_experiment_id,
            payload={
                "selection_record_id": selection_record.selection_record_id,
                "m3_approval_id": selection_record.final_test_authorization.authorization_id,
                "final_test_status": final_res.status.value,
            },
            error=final_res.error,
        )
        return selection_record.model_copy(
            update={
                "final_test_completed": True,
                "final_test_result": final_res,
                "events": (*selection_record.events, auth_event),
            }
        )
