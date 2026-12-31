"""M3.1 — Experiment evidence normalization and protocol-compatibility eligibility checks."""

from __future__ import annotations

from collections.abc import Sequence

from agentic_automl.contracts import DatasetReference, ErrorCategory
from agentic_automl.evaluation.reliability_schemas import (
    AssessmentStage,
    DiagnosticStatus,
    PartitionKind,
    ReliabilityAssessmentResult,
)
from agentic_automl.evaluation.selection_schemas import (
    CandidateEvidenceRecord,
    EligibilityDecision,
    EligibilityStatus,
    ReliabilityPolicyMode,
    SelectionError,
    SelectionErrorCode,
    SelectionPolicy,
    make_selection_error,
)
from agentic_automl.hpo import HPOSummaryResult, TrialOutcomeStatus
from agentic_automl.pipelines import PipelineTaskType
from agentic_automl.training import MetricIdentity, TrainingJobStatus, TrainingResult


def _same_dataset(a: DatasetReference, b: DatasetReference) -> bool:
    return (
        a.dataset_id == b.dataset_id
        and a.dataset_version == b.dataset_version
        and a.fingerprint_sha256 == b.fingerprint_sha256
    )


class EvidenceCollector:
    """Collects and normalizes M1, M2, and pre-selection M4 evidence for M3 comparison."""

    def collect(
        self,
        *,
        training_results: Sequence[TrainingResult] = (),
        hpo_summaries: Sequence[HPOSummaryResult] = (),
        pre_selection_reliability: Sequence[ReliabilityAssessmentResult] = (),
    ) -> tuple[CandidateEvidenceRecord, ...]:
        rel_by_key: dict[tuple[str, str], ReliabilityAssessmentResult] = {}
        for rel in pre_selection_reliability:
            if rel.stage != AssessmentStage.PRE_SELECTION:
                raise SelectionError(
                    make_selection_error(
                        SelectionErrorCode.INVALID_RELIABILITY_STAGE,
                        "M3 selection eligibility only accepts PRE_SELECTION M4 evidence",
                        category=ErrorCategory.VALIDATION,
                    )
                )
            if rel.partition_used == PartitionKind.FINAL_TEST:
                raise SelectionError(
                    make_selection_error(
                        SelectionErrorCode.INVALID_RELIABILITY_STAGE,
                        "M4 reliability evidence cannot originate from FINAL_TEST partition",
                        category=ErrorCategory.PRIVACY,
                    )
                )
            rel_by_key[(rel.candidate_id, rel.pipeline_config_hash)] = rel

        records_by_key: dict[tuple[str, str], CandidateEvidenceRecord] = {}

        def _add_training(tr: TrainingResult, *, source_kind: str) -> None:
            key = (tr.candidate_id, tr.pipeline_config_hash)
            rel = rel_by_key.get(key)
            score = tr.validation_metrics.primary_score if tr.validation_metrics else None
            cv_std = tr.diagnostics.val_primary_std
            records_by_key[key] = CandidateEvidenceRecord(
                candidate_id=tr.candidate_id,
                experiment_id=tr.experiment_id,
                source_kind=source_kind,
                is_baseline=tr.is_baseline,
                estimator_id=tr.estimator_id,
                estimator_params=tr.estimator_params,
                pipeline_config_hash=tr.pipeline_config_hash,
                dataset_reference=tr.dataset_reference,
                task_type=tr.task_type,
                status=tr.status,
                metric_identity=tr.metric_identity,
                primary_score=score,
                cv_std=cv_std,
                duration_seconds=tr.duration_seconds,
                pipeline_complexity_steps=max(1, len(tr.estimator_params)),
                reliability_status=rel.overall_status if rel is not None else None,
                reliability_assessment_id=rel.assessment_id if rel is not None else None,
            )

        for tr in training_results:
            _add_training(
                tr,
                source_kind="m1_baseline" if tr.is_baseline else "m1_candidate",
            )

        for summary in hpo_summaries:
            for trial in summary.trials:
                if trial.training_result is not None and trial.status in {
                    TrialOutcomeStatus.COMPLETED,
                    TrialOutcomeStatus.COMPLETED_POOR_PERFORMANCE,
                }:
                    tr = trial.training_result
                    key = (tr.candidate_id, tr.pipeline_config_hash)
                    rel = rel_by_key.get(key)
                    spec = (
                        summary.best_pipeline_spec
                        if summary.best_candidate_id == tr.candidate_id
                        else None
                    )
                    records_by_key[key] = CandidateEvidenceRecord(
                        candidate_id=tr.candidate_id,
                        experiment_id=tr.experiment_id,
                        source_kind="m2_trial",
                        is_baseline=False,
                        estimator_id=tr.estimator_id,
                        estimator_params=tr.estimator_params,
                        pipeline_config_hash=tr.pipeline_config_hash,
                        dataset_reference=tr.dataset_reference,
                        task_type=tr.task_type,
                        status=tr.status,
                        metric_identity=tr.metric_identity,
                        primary_score=(
                            tr.validation_metrics.primary_score
                            if tr.validation_metrics
                            else None
                        ),
                        cv_std=tr.diagnostics.val_primary_std,
                        duration_seconds=tr.duration_seconds,
                        pipeline_complexity_steps=max(1, len(tr.estimator_params)),
                        reliability_status=rel.overall_status if rel is not None else None,
                        reliability_assessment_id=rel.assessment_id if rel is not None else None,
                        pipeline_spec=spec,
                    )

        return tuple(records_by_key.values())


class EligibilityChecker:
    """Validates candidate status, dataset/metric/split protocol compatibility, and policy rules."""

    def check(
        self,
        candidates: Sequence[CandidateEvidenceRecord],
        *,
        policy: SelectionPolicy,
        expected_dataset_reference: DatasetReference,
        expected_task_type: PipelineTaskType,
        expected_split_id: str | None = None,
    ) -> tuple[tuple[CandidateEvidenceRecord, ...], tuple[EligibilityDecision, ...]]:
        """Classify every candidate as ELIGIBLE, INELIGIBLE, or INCOMPLETE."""
        eligible: list[CandidateEvidenceRecord] = []
        decisions: list[EligibilityDecision] = []

        ref_identity: MetricIdentity | None = None
        ref_split_id = expected_split_id

        for cand in candidates:
            reasons: list[str] = []
            incomplete = False

            if not _same_dataset(cand.dataset_reference, expected_dataset_reference):
                reasons.append("Dataset ID, version, or fingerprint mismatch")

            if cand.task_type != expected_task_type:
                reasons.append(
                    f"Task type '{cand.task_type.value}' mismatches '{expected_task_type.value}'"
                )

            if cand.status not in {
                TrainingJobStatus.SUCCEEDED,
                TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE,
            }:
                reasons.append(f"Non-completed training status '{cand.status.value}'")
            elif cand.primary_score is None or cand.metric_identity is None:
                incomplete = True
                reasons.append("Missing validation primary_score or MetricIdentity")

            if cand.metric_identity is not None:
                mi = cand.metric_identity
                if mi.metric_name != policy.primary_metric.strip().lower():
                    reasons.append(
                        f"Metric '{mi.metric_name}' mismatches policy primary_metric "
                        f"'{policy.primary_metric}'"
                    )
                if mi.direction != policy.direction:
                    reasons.append(
                        f"Metric direction '{mi.direction.value}' mismatches policy "
                        f"'{policy.direction.value}'"
                    )
                if ref_split_id is None and not reasons:
                    ref_split_id = mi.split_id
                elif ref_split_id is not None and mi.split_id != ref_split_id:
                    reasons.append("Split identity mismatch across candidates")

                if ref_identity is None and not reasons:
                    ref_identity = mi
                elif (
                    ref_identity is not None
                    and not reasons
                    and (
                        mi.averaging != ref_identity.averaging
                        or mi.multiclass_mode != ref_identity.multiclass_mode
                        or mi.validation_protocol != ref_identity.validation_protocol
                    )
                ):
                    reasons.append(
                        "Incompatible evaluation protocol (averaging, multiclass mode, or CV)"
                    )

            if (
                policy.max_duration_seconds is not None
                and cand.duration_seconds > policy.max_duration_seconds
            ):
                reasons.append(
                    f"Duration {cand.duration_seconds:.2f}s exceeds constraint "
                    f"{policy.max_duration_seconds:.2f}s"
                )

            if policy.reliability_mode == ReliabilityPolicyMode.REQUIRED_NON_FAIL:
                if cand.reliability_status is None:
                    incomplete = True
                    reasons.append("Required pre-selection M4 reliability evidence is missing")
                elif cand.reliability_status in {
                    DiagnosticStatus.FAILED,
                    DiagnosticStatus.INCONCLUSIVE,
                }:
                    reasons.append(
                        f"Pre-selection reliability status '{cand.reliability_status.value}' "
                        "failed policy requirement"
                    )
            elif policy.reliability_mode == ReliabilityPolicyMode.REQUIRED_PASS:
                if cand.reliability_status is None:
                    incomplete = True
                    reasons.append("Required pre-selection M4 reliability evidence is missing")
                elif cand.reliability_status != DiagnosticStatus.PASSED:
                    reasons.append(
                        f"Pre-selection reliability status '{cand.reliability_status.value}' "
                        "did not satisfy REQUIRED_PASS policy"
                    )

            if reasons:
                status = (
                    EligibilityStatus.INCOMPLETE
                    if incomplete and len(reasons) == 1
                    else EligibilityStatus.INELIGIBLE
                )
                decisions.append(
                    EligibilityDecision(
                        candidate_id=cand.candidate_id,
                        status=status,
                        reasons=tuple(reasons),
                    )
                )
            else:
                eligible.append(cand)
                decisions.append(
                    EligibilityDecision(
                        candidate_id=cand.candidate_id,
                        status=EligibilityStatus.ELIGIBLE,
                        reasons=("All protocol, status, and policy checks passed",),
                    )
                )

        return tuple(eligible), tuple(decisions)
