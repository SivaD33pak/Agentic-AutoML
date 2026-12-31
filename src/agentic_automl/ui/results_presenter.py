"""S2.1–S2.4 Deterministic presentation builder for the five-section results dashboard."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from agentic_automl.agents.orchestration_schemas import WorkflowRunRecord
from agentic_automl.artifacts import ArtifactSummary
from agentic_automl.contracts import ArtifactKind
from agentic_automl.evaluation import (
    AssessmentStage,
    EligibilityStatus,
    PartitionKind,
    ReliabilityAssessmentResult,
    SelectionRecord,
)
from agentic_automl.hpo import HPOSummaryResult
from agentic_automl.memory import EvaluationStage, RunLineageBundle
from agentic_automl.reporting import RenderedReportOutput
from agentic_automl.training import FinalTestEvaluationResult, TrainingJobStatus, TrainingResult
from agentic_automl.ui.sanitization import build_safe_error_view, sanitize_ui_text
from agentic_automl.ui.schemas import (
    CandidateComparisonSectionView,
    ComparableCandidateRow,
    ContextualMetricItem,
    HPOHistorySectionView,
    HPOTrialRow,
    IncomparableCandidateRow,
    ModelPerformanceSectionView,
    ReliabilityEvidenceCard,
    ReliabilityExplainabilitySectionView,
    ResultsDashboardView,
    RunEventView,
    RunNavigationTarget,
    RunSummarySectionView,
)


def _fmt_metric(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "Unavailable"
    return f"{value:.4f}"


def _build_metric_item(
    *,
    metric_name: str,
    value: float | None,
    direction: str | None,
    task_type: str | None,
    evaluation_protocol: str | None,
    split_identity: str | None,
    partition_label: str,
    quality_flag: str | None,
    source_run_id: str,
    source_candidate_id: str | None,
    unavailable_reason: str | None = None,
) -> ContextualMetricItem:
    avail = value is not None and math.isfinite(value)
    return ContextualMetricItem(
        metric_name=metric_name,
        value=float(value) if avail and value is not None else None,
        formatted_value=_fmt_metric(value),
        available=avail,
        unavailable_reason=None if avail else (unavailable_reason or "Metric value not recorded"),
        direction=direction,
        task_type=task_type,
        evaluation_protocol=evaluation_protocol,
        split_identity=split_identity,
        partition_label=partition_label,
        quality_flag=quality_flag,
        source_run_id=source_run_id,
        source_candidate_id=source_candidate_id,
    )


def build_results_dashboard(
    *,
    run_id: str,
    run_record: WorkflowRunRecord | None = None,
    lineage_bundle: RunLineageBundle | None = None,
    training_results: Sequence[TrainingResult] = (),
    hpo_summaries: Sequence[HPOSummaryResult] = (),
    selection_record: SelectionRecord | None = None,
    reliability_results: Sequence[ReliabilityAssessmentResult] = (),
    report: RenderedReportOutput | None = None,
    artifact_summary: ArtifactSummary | None = None,
    trials_offset: int = 0,
    trials_limit: int = 50,
) -> ResultsDashboardView:
    """Assemble S2's five logical dashboard sections strictly from authoritative records."""
    eff_selection = selection_record or (
        run_record.selection_record if run_record is not None else None
    )
    eff_report = report or (run_record.report if run_record is not None else None)
    e1_run = lineage_bundle.run if lineage_bundle is not None else None

    auth_state = (
        run_record.state.value
        if run_record is not None
        else (e1_run.lifecycle_status if e1_run is not None else "UNAVAILABLE")
    )
    task_type = (
        e1_run.task_type
        if e1_run is not None
        else (
            run_record.snapshot.context.task_type
            if run_record is not None
            else None
        )
    )
    if task_type is None and training_results:
        task_type = training_results[0].task_type.value

    ds_ref = (
        run_record.snapshot.context.dataset_reference
        if run_record is not None
        else (eff_selection.dataset_reference if eff_selection is not None else None)
    )
    ds_id = (
        e1_run.dataset_descriptor.dataset_id
        if e1_run is not None
        else (ds_ref.dataset_id if ds_ref is not None else None)
    )
    ds_ver = (
        e1_run.dataset_descriptor.dataset_version
        if e1_run is not None
        else (ds_ref.dataset_version if ds_ref is not None else None)
    )
    ds_rows = (
        e1_run.dataset_descriptor.row_count
        if e1_run is not None
        else (ds_ref.row_count if ds_ref is not None else None)
    )
    ds_cols = (
        e1_run.dataset_descriptor.column_count
        if e1_run is not None
        else (ds_ref.column_count if ds_ref is not None else None)
    )
    ds_avail = e1_run.dataset_reference_available if e1_run is not None else True

    selected_cand_id = (
        eff_selection.selected_candidate_id
        if eff_selection is not None
        else (e1_run.selected_candidate_id if e1_run is not None else None)
    )
    selected_est_id = eff_selection.selected_estimator_id if eff_selection is not None else None
    if selected_est_id is None and selected_cand_id is not None and lineage_bundle is not None:
        for t in lineage_bundle.trials:
            if t.candidate_id == selected_cand_id:
                selected_est_id = t.estimator_id
                break

    warnings_list: list[str] = []
    if run_record is not None:
        warnings_list.extend(sanitize_ui_text(w) for w in run_record.warnings if w)
    if eff_selection is not None:
        warnings_list.extend(sanitize_ui_text(w) for w in eff_selection.warnings if w)
    if not ds_avail:
        warnings_list.append(
            "Dataset version was deleted; historical experiment metrics remain preserved."
        )

    pkg_status = (
        artifact_summary.lifecycle_state.value
        if artifact_summary is not None
        else (
            str(run_record.diagnostics.get("packaging_status"))
            if run_record is not None and "packaging_status" in run_record.diagnostics
            else None
        )
    )
    pkg_error = (
        build_safe_error_view(artifact_summary.verification_error)
        if artifact_summary is not None and artifact_summary.verification_error is not None
        else (
            build_safe_error_view(
                None,
                fallback_message=str(run_record.diagnostics.get("packaging_error")),
            )
            if run_record is not None and run_record.diagnostics.get("packaging_error")
            else None
        )
    )

    rep_art_id: str | None = None
    rep_available = False
    rep_status: str | None = None
    if eff_report is not None:
        rep_available = True
        rep_status = eff_report.report.report_status.value
        if eff_report.html_artifact_ref is not None:
            rep_art_id = eff_report.html_artifact_ref.artifact_id
    elif lineage_bundle is not None:
        for art in lineage_bundle.artifacts:
            if art.kind in {ArtifactKind.REPORT_HTML, ArtifactKind.REPORT_JSON}:
                rep_available = art.availability_state.value == "available"
                if art.kind == ArtifactKind.REPORT_HTML or rep_art_id is None:
                    rep_art_id = art.artifact_id

    run_summary = RunSummarySectionView(
        run_id=run_id,
        authoritative_state=auth_state,
        task_type=task_type,
        objective_sanitized=(
            sanitize_ui_text(e1_run.objective_sanitized)
            if e1_run is not None
            else (
                sanitize_ui_text(run_record.snapshot.context.objective_reference)
                if run_record is not None
                else None
            )
        ),
        dataset_id=ds_id,
        dataset_version=ds_ver,
        dataset_row_count=ds_rows,
        dataset_column_count=ds_cols,
        dataset_available=ds_avail,
        selected_candidate_id=selected_cand_id,
        selected_estimator_id=selected_est_id,
        selection_outcome_status=(
            eff_selection.outcome_status.value if eff_selection is not None else None
        ),
        warnings=tuple(dict.fromkeys(warnings_list)),
        limitations=tuple(
            sanitize_ui_text(str(x))
            for x in (
                eff_report.report.limitations_and_warnings.get("limitations", [])
                if eff_report is not None
                else ()
            )
        ),
        packaging_status=pkg_status,
        packaging_error=pkg_error,
        artifact_id=artifact_summary.artifact_id if artifact_summary is not None else None,
        report_available=rep_available,
        report_status=rep_status,
    )

    # ------------------------------------------------------------------
    # Section 2.2 — Model Performance (partition-separated, zero recompute)
    # ------------------------------------------------------------------
    dev_val_metrics: list[ContextualMetricItem] = []
    train_metrics: list[ContextualMetricItem] = []
    final_test_metrics: list[ContextualMetricItem] = []
    fold_chart_rows: list[dict[str, Any]] = []

    all_trs = list(training_results)
    for hpo in hpo_summaries:
        if hpo.best_training_result is not None:
            all_trs.append(hpo.best_training_result)

    if all_trs:
        for tr in all_trs:
            mi = tr.metric_identity
            proto = mi.validation_protocol.value if mi is not None else None
            split_id = mi.split_id if mi is not None else None
            direction = mi.direction.value if mi is not None else None
            if tr.validation_metrics is not None:
                for m_name, m_val in tr.validation_metrics.metrics.items():
                    dev_val_metrics.append(
                        _build_metric_item(
                            metric_name=m_name,
                            value=m_val,
                            direction=direction
                            if m_name == tr.validation_metrics.primary_metric_name
                            else None,
                            task_type=tr.task_type.value,
                            evaluation_protocol=proto,
                            split_identity=split_id,
                            partition_label="validation",
                            quality_flag=(
                                "poor_performance"
                                if tr.diagnostics.poor_performance
                                else "valid"
                            ),
                            source_run_id=tr.run_id,
                            source_candidate_id=tr.candidate_id,
                            unavailable_reason=tr.validation_metrics.unavailable_metrics.get(
                                m_name
                            ),
                        )
                    )
            if tr.train_metrics is not None:
                train_metrics.append(
                    _build_metric_item(
                        metric_name=tr.train_metrics.primary_metric_name,
                        value=tr.train_metrics.primary_score,
                        direction=direction,
                        task_type=tr.task_type.value,
                        evaluation_protocol=proto,
                        split_identity=split_id,
                        partition_label="training",
                        quality_flag="valid",
                        source_run_id=tr.run_id,
                        source_candidate_id=tr.candidate_id,
                    )
                )
        focus_tr = next(
            (t for t in all_trs if selected_cand_id and t.candidate_id == selected_cand_id),
            all_trs[0],
        )
        for fold in focus_tr.fold_results:
            fold_chart_rows.append(
                {
                    "fold": fold.fold_index,
                    "train_score": fold.train_metrics.primary_score,
                    "validation_score": fold.val_metrics.primary_score,
                    "candidate_id": focus_tr.candidate_id,
                }
            )
    elif lineage_bundle is not None:
        for m in lineage_bundle.metrics:
            item = _build_metric_item(
                metric_name=m.metric_name,
                value=m.metric_value,
                direction=m.direction,
                task_type=task_type,
                evaluation_protocol=m.evaluation_protocol,
                split_identity=m.split_identity,
                partition_label=m.evaluation_stage.value,
                quality_flag=m.quality_flag.value,
                source_run_id=m.run_id,
                source_candidate_id=m.candidate_id,
            )
            if m.evaluation_stage == EvaluationStage.TRAINING:
                train_metrics.append(item)
            elif m.evaluation_stage == EvaluationStage.FINAL_TEST:
                final_test_metrics.append(item)
            else:
                dev_val_metrics.append(item)

    final_test_res: FinalTestEvaluationResult | None = (
        eff_selection.final_test_result if eff_selection is not None else None
    )
    final_test_authorized = False
    if final_test_res is not None:
        final_test_authorized = True
        mi_ft = final_test_res.metric_identity
        if final_test_res.test_metrics is not None:
            for m_name, m_val in final_test_res.test_metrics.metrics.items():
                final_test_metrics.append(
                    _build_metric_item(
                        metric_name=m_name,
                        value=m_val,
                        direction=(
                            mi_ft.direction.value
                            if mi_ft is not None
                            and m_name == final_test_res.test_metrics.primary_metric_name
                            else None
                        ),
                        task_type=mi_ft.task_type.value if mi_ft is not None else task_type,
                        evaluation_protocol=(
                            mi_ft.validation_protocol.value if mi_ft is not None else None
                        ),
                        split_identity=mi_ft.split_id if mi_ft is not None else None,
                        partition_label="final_test",
                        quality_flag=(
                            "valid"
                            if final_test_res.status == TrainingJobStatus.SUCCEEDED
                            else "incomplete"
                        ),
                        source_run_id=final_test_res.run_id,
                        source_candidate_id=final_test_res.candidate_id,
                        unavailable_reason=final_test_res.test_metrics.unavailable_metrics.get(
                            m_name
                        ),
                    )
                )
        elif final_test_res.error is not None:
            final_test_metrics.append(
                _build_metric_item(
                    metric_name=(
                        eff_selection.policy.primary_metric
                        if eff_selection is not None
                        else "primary_metric"
                    ),
                    value=None,
                    direction=None,
                    task_type=task_type,
                    evaluation_protocol=None,
                    split_identity=None,
                    partition_label="final_test",
                    quality_flag="incomplete",
                    source_run_id=final_test_res.run_id,
                    source_candidate_id=final_test_res.candidate_id,
                    unavailable_reason=sanitize_ui_text(final_test_res.error.message),
                )
            )
    elif final_test_metrics:
        final_test_authorized = True

    final_test_notice = (
        "Authorized M3 final-test evaluation recorded on untouched test partition."
        if final_test_authorized
        else "Final-test partition was not evaluated or authorized for this run; only "
        "development/validation metrics are shown."
    )

    per_class_rows: list[dict[str, Any]] = []
    for rel in reliability_results:
        if (
            rel.partition_used != PartitionKind.FINAL_TEST
            and rel.class_diagnostics is not None
            and rel.class_diagnostics.applicable
        ):
            for pcm in rel.class_diagnostics.per_class_metrics:
                per_class_rows.append(
                    {
                        "candidate_id": rel.candidate_id,
                        "class_label": pcm.class_label,
                        "support": pcm.support,
                        "precision": pcm.precision,
                        "recall": pcm.recall,
                        "f1": pcm.f1,
                    }
                )

    unsupported_notices: list[str] = []
    if not fold_chart_rows:
        unsupported_notices.append(
            "Fold-by-fold performance plot unavailable because fold records were not supplied."
        )
    if not per_class_rows:
        unsupported_notices.append(
            "Per-class classification table/confusion breakdown unavailable from recorded M4 "
            "outputs."
        )

    primary_metric_name = (
        eff_selection.policy.primary_metric
        if eff_selection is not None
        else (
            e1_run.primary_metric
            if e1_run is not None
            else (dev_val_metrics[0].metric_name if dev_val_metrics else None)
        )
    )

    model_performance = ModelPerformanceSectionView(
        task_type=task_type,
        primary_metric=primary_metric_name,
        dev_validation_metrics=tuple(dev_val_metrics),
        training_metrics=tuple(train_metrics),
        final_test_metrics=tuple(final_test_metrics),
        final_test_authorized=final_test_authorized,
        final_test_notice=final_test_notice,
        fold_chart_rows=tuple(fold_chart_rows),
        per_class_rows=tuple(per_class_rows),
        unsupported_visual_notices=tuple(unsupported_notices),
    )

    # ------------------------------------------------------------------
    # Section 2.3 — Candidate Comparison (dev/val only, M3 authoritative)
    # ------------------------------------------------------------------
    comparable_rows: list[ComparableCandidateRow] = []
    incomparable_rows: list[IncomparableCandidateRow] = []

    if eff_selection is not None:
        tr_by_cid = {tr.candidate_id: tr for tr in all_trs}
        for entry in eff_selection.comparison_table:
            tr_match = tr_by_cid.get(entry.candidate_id)
            proto = (
                tr_match.metric_identity.validation_protocol.value
                if tr_match is not None and tr_match.metric_identity is not None
                else "development_validation"
            )
            split_id = (
                tr_match.metric_identity.split_id
                if tr_match is not None and tr_match.metric_identity is not None
                else "unknown"
            )
            comparable_rows.append(
                ComparableCandidateRow(
                    rank=entry.rank,
                    candidate_id=entry.candidate_id,
                    estimator_id=entry.estimator_id,
                    primary_metric=entry.primary_metric,
                    primary_score=entry.primary_score,
                    cv_std=entry.cv_std,
                    duration_seconds=entry.duration_seconds,
                    evaluation_protocol=proto,
                    split_identity=split_id,
                    partition_label="validation",
                    is_baseline=entry.is_baseline,
                    is_selected=(entry.candidate_id == eff_selection.selected_candidate_id),
                    tied_with_top=entry.tied_with_top,
                    reliability_status=(
                        entry.reliability_status.value
                        if entry.reliability_status is not None
                        else None
                    ),
                )
            )
        for dec in eff_selection.eligibility_decisions:
            if dec.status != EligibilityStatus.ELIGIBLE:
                tr_match = tr_by_cid.get(dec.candidate_id)
                incomparable_rows.append(
                    IncomparableCandidateRow(
                        candidate_id=dec.candidate_id,
                        estimator_id=tr_match.estimator_id if tr_match is not None else None,
                        status=dec.status.value,
                        reasons=dec.reasons,
                    )
                )
    elif lineage_bundle is not None:
        # Strict like-for-like grouping using E1 primary dev/val metrics only (never FINAL_TEST).
        dev_primary = [
            m
            for m in lineage_bundle.metrics
            if m.is_primary
            and m.evaluation_stage in {EvaluationStage.VALIDATION, EvaluationStage.CROSS_VALIDATION}
        ]
        if dev_primary:
            anchor = dev_primary[0]
            ref_metric = e1_run.primary_metric if e1_run and e1_run.primary_metric else (
                anchor.metric_name
            )
            ref_proto = e1_run.validation_protocol if e1_run and e1_run.validation_protocol else (
                anchor.evaluation_protocol
            )
            ref_split = anchor.split_identity
            compatible: list[tuple[Any, str]] = []
            for m in dev_primary:
                cid = m.candidate_id or "unknown"
                if (
                    m.metric_name != ref_metric
                    or m.evaluation_protocol != ref_proto
                    or m.split_identity != ref_split
                ):
                    incomparable_rows.append(
                        IncomparableCandidateRow(
                            candidate_id=cid,
                            estimator_id=m.estimator_id,
                            status="incomparable_protocol",
                            reasons=(
                                f"Mismatch against reference protocol "
                                f"({ref_metric}/{ref_proto}/{ref_split[:8]}): got "
                                f"({m.metric_name}/{m.evaluation_protocol}/{m.split_identity[:8]})",
                            ),
                        )
                    )
                else:
                    compatible.append((m, cid))

            reverse = anchor.direction == "maximize"
            compatible.sort(key=lambda pair: pair[0].metric_value, reverse=reverse)
            for idx, (m, cid) in enumerate(compatible, start=1):
                comparable_rows.append(
                    ComparableCandidateRow(
                        rank=idx,
                        candidate_id=cid,
                        estimator_id=m.estimator_id or "unknown",
                        primary_metric=m.metric_name,
                        primary_score=m.metric_value,
                        cv_std=None,
                        duration_seconds=0.0,
                        evaluation_protocol=m.evaluation_protocol,
                        split_identity=m.split_identity,
                        partition_label=m.evaluation_stage.value,
                        is_selected=(cid == selected_cand_id),
                    )
                )

    candidate_comparison = CandidateComparisonSectionView(
        selection_policy_summary=(
            f"primary_metric={eff_selection.policy.primary_metric}, "
            f"direction={eff_selection.policy.direction.value}, "
            f"reliability_mode={eff_selection.policy.reliability_mode.value}"
            if eff_selection is not None
            else None
        ),
        selection_outcome_status=(
            eff_selection.outcome_status.value if eff_selection is not None else None
        ),
        selected_candidate_id=selected_cand_id,
        selection_rationale=(
            sanitize_ui_text(eff_selection.selection_rationale)
            if eff_selection is not None
            else None
        ),
        tie_detected=eff_selection.tie_detected if eff_selection is not None else False,
        tie_breaker_used=(
            eff_selection.tie_breaker_used.value
            if eff_selection is not None and eff_selection.tie_breaker_used is not None
            else None
        ),
        comparable_candidates=tuple(comparable_rows),
        excluded_or_incomparable_candidates=tuple(incomparable_rows),
        final_test_winner_metrics=tuple(final_test_metrics),
    )

    # ------------------------------------------------------------------
    # Section 2.4 — HPO Trials & Experiment History (recorded only, paged)
    # ------------------------------------------------------------------
    all_trial_rows: list[HPOTrialRow] = []
    status_counts: dict[str, int] = {}
    missing_notices: list[str] = []
    study_name: str | None = None
    hpo_est_id: str | None = None
    hpo_metric: str | None = None
    hpo_dir: str | None = None
    hpo_sampler: str | None = None
    hpo_budget_summary: str | None = None

    if hpo_summaries:
        primary_hpo = hpo_summaries[0]
        study_name = primary_hpo.study_name
        hpo_est_id = primary_hpo.estimator_id
        hpo_metric = primary_hpo.primary_metric
        hpo_dir = primary_hpo.direction.value
        hpo_sampler = primary_hpo.sampler.value
        hpo_budget_summary = (
            f"recorded={primary_hpo.total_trials_run} / "
            f"max_trials={primary_hpo.budget_requested.max_trials}, "
            f"timeout={primary_hpo.budget_requested.total_timeout_seconds:.1f}s"
        )
        for hpo in hpo_summaries:
            for trl in hpo.trials:
                st_val = trl.status.value
                status_counts[st_val] = status_counts.get(st_val, 0) + 1
                obj_val = trl.objective_value
                all_trial_rows.append(
                    HPOTrialRow(
                        trial_number=trl.trial_number,
                        candidate_id=trl.trial_candidate_id,
                        experiment_id=hpo.experiment_id,
                        estimator_id=hpo.estimator_id,
                        status=st_val,
                        objective_value=obj_val,
                        objective_display=_fmt_metric(obj_val),
                        duration_seconds=trl.duration_seconds,
                        params=dict(trl.params),
                    )
                )
    elif lineage_bundle is not None and lineage_bundle.trials:
        metric_by_cand: dict[str, float] = {}
        for m in lineage_bundle.metrics:
            if (
                m.is_primary
                and m.candidate_id is not None
                and m.evaluation_stage != EvaluationStage.FINAL_TEST
            ):
                metric_by_cand[m.candidate_id] = m.metric_value
        dur_by_cand: dict[str, float] = {}
        for res in lineage_bundle.resources:
            if res.candidate_id is not None and res.duration_seconds is not None:
                dur_by_cand[res.candidate_id] = res.duration_seconds

        hpo_metric = e1_run.primary_metric if e1_run is not None else None
        for trl in lineage_bundle.trials:
            status_counts[trl.status] = status_counts.get(trl.status, 0) + 1
            obj_val = metric_by_cand.get(trl.candidate_id)
            all_trial_rows.append(
                HPOTrialRow(
                    trial_number=trl.trial_number,
                    candidate_id=trl.candidate_id,
                    experiment_id=trl.experiment_id,
                    estimator_id=trl.estimator_id,
                    status=trl.status,
                    objective_value=obj_val,
                    objective_display=_fmt_metric(obj_val),
                    duration_seconds=dur_by_cand.get(trl.candidate_id),
                    params=dict(trl.hyperparameters),
                    is_baseline=trl.is_baseline,
                )
            )
    else:
        missing_notices.append("No recorded HPO trials or candidate execution history available.")

    eff_offset = max(0, trials_offset)
    eff_limit = max(1, trials_limit)
    total_trials = len(all_trial_rows)
    paged_trials = tuple(all_trial_rows[eff_offset : eff_offset + eff_limit])
    traj_points = tuple(
        {
            "index": idx,
            "trial_number": row.trial_number if row.trial_number is not None else idx,
            "candidate_id": row.candidate_id,
            "objective_value": row.objective_value,
            "status": row.status,
        }
        for idx, row in enumerate(all_trial_rows)
        if row.objective_value is not None and math.isfinite(row.objective_value)
    )
    if all_trial_rows and len(traj_points) < len(all_trial_rows):
        missing_notices.append(
            "Trials with missing/failed objective values are omitted from the trajectory plot "
            "and never interpolated."
        )

    events_out: list[RunEventView] = []
    if run_record is not None and run_record.events:
        for ev in run_record.events:
            events_out.append(
                RunEventView(
                    event_type=ev.event_type,
                    category=ev.category.value,
                    producer=ev.producer,
                    occurred_at=ev.occurred_at,
                    summary=sanitize_ui_text(
                        str(ev.payload.get("to_state") or ev.payload.get("status") or ev.event_type)
                    ),
                )
            )
    elif lineage_bundle is not None:
        for ev in lineage_bundle.events:
            events_out.append(
                RunEventView(
                    event_type=ev.event_type,
                    category=ev.category,
                    producer=ev.producer,
                    occurred_at=ev.occurred_at,
                    summary=sanitize_ui_text(
                        str(ev.payload.get("to_state") or ev.payload.get("status") or ev.event_type)
                    ),
                )
            )

    hpo_history = HPOHistorySectionView(
        hpo_available=bool(all_trial_rows),
        study_name=study_name,
        estimator_id=hpo_est_id,
        primary_metric=hpo_metric,
        direction=hpo_dir,
        sampler=hpo_sampler,
        recorded_budget_summary=hpo_budget_summary,
        status_counts=status_counts,
        trials_page=paged_trials,
        total_trials=total_trials,
        page_offset=eff_offset,
        page_limit=eff_limit,
        has_more=(eff_offset + len(paged_trials)) < total_trials,
        objective_trajectory_points=traj_points,
        experiment_events=tuple(events_out),
        missing_data_notices=tuple(missing_notices),
    )

    # ------------------------------------------------------------------
    # Section 2.5 — Reliability & Explainability (two-stage M4, non-causal)
    # ------------------------------------------------------------------
    pre_cards: list[ReliabilityEvidenceCard] = []
    post_cards: list[ReliabilityEvidenceCard] = []
    shap_global: list[dict[str, Any]] = []
    shap_local: list[dict[str, Any]] = []
    shap_caveat: str | None = None
    cal_bins: list[dict[str, Any]] = []
    pert_outcomes: list[dict[str, Any]] = []
    rel_limitations: list[str] = []
    rel_warnings: list[str] = []
    rel_notices: list[str] = []

    for rel in reliability_results:
        if rel.partition_used == PartitionKind.FINAL_TEST:
            rel_warnings.append(
                f"Ignored invalid M4 record '{rel.assessment_id}' claiming FINAL_TEST partition."
            )
            continue

        card = ReliabilityEvidenceCard(
            assessment_id=rel.assessment_id,
            candidate_id=rel.candidate_id,
            stage=rel.stage.value,
            partition_used=rel.partition_used.value,
            overall_status=rel.overall_status.value,
            robustness_status=rel.robustness.status.value if rel.robustness else None,
            max_metric_degradation=(
                rel.robustness.max_metric_degradation if rel.robustness else None
            ),
            stability_status=rel.stability.status.value if rel.stability else None,
            bootstrap_metric_mean=(
                rel.stability.bootstrap_metric_mean if rel.stability else None
            ),
            bootstrap_metric_std=(
                rel.stability.bootstrap_metric_std if rel.stability else None
            ),
            calibration_status=rel.calibration.status.value if rel.calibration else None,
            brier_score=rel.calibration.brier_score if rel.calibration else None,
            ece=rel.calibration.expected_calibration_error if rel.calibration else None,
            shap_status=rel.shap_explanations.status.value if rel.shap_explanations else None,
            shap_explainer_type=(
                rel.shap_explanations.explainer_type if rel.shap_explanations else None
            ),
            caveats=tuple(sanitize_ui_text(c) for c in rel.caveats),
            limitations=tuple(sanitize_ui_text(x) for x in rel.limitations),
            warnings=tuple(sanitize_ui_text(w) for w in rel.warnings),
        )
        if rel.stage == AssessmentStage.PRE_SELECTION:
            pre_cards.append(card)
        else:
            post_cards.append(card)

        rel_limitations.extend(card.limitations)
        rel_warnings.extend(card.warnings)

        if rel.calibration is not None and rel.calibration.applicable:
            for b in rel.calibration.bins:
                cal_bins.append(
                    {
                        "candidate_id": rel.candidate_id,
                        "stage": rel.stage.value,
                        "bin_index": b.bin_index,
                        "mean_confidence": b.mean_confidence,
                        "empirical_accuracy": b.empirical_accuracy,
                        "count": b.count,
                    }
                )
        if rel.robustness is not None:
            for out in rel.robustness.outcomes:
                pert_outcomes.append(
                    {
                        "candidate_id": rel.candidate_id,
                        "stage": rel.stage.value,
                        "kind": out.spec.kind,
                        "magnitude": out.spec.magnitude,
                        "status": out.status.value,
                        "metric_degradation": out.metric_degradation,
                        "prediction_flip_rate": out.prediction_flip_rate,
                    }
                )
        if rel.shap_explanations is not None:
            if rel.shap_explanations.applicable and rel.shap_explanations.global_importance:
                shap_caveat = sanitize_ui_text(rel.shap_explanations.caveat)
                for feat in rel.shap_explanations.global_importance:
                    shap_global.append(
                        {
                            "candidate_id": rel.candidate_id,
                            "stage": rel.stage.value,
                            "feature_name": sanitize_ui_text(feat.feature_name),
                            "importance": feat.importance_or_value,
                        }
                    )
                for loc in rel.shap_explanations.local_explanations:
                    shap_local.append(
                        {
                            "candidate_id": rel.candidate_id,
                            "sample_index": loc.sample_index,
                            "base_value": loc.base_value,
                            "top_features": [
                                {
                                    "feature_name": sanitize_ui_text(c.feature_name),
                                    "value": c.importance_or_value,
                                }
                                for c in loc.top_contributions
                            ],
                        }
                    )
            else:
                rel_notices.append(
                    f"SHAP explanations for '{rel.candidate_id}' are "
                    f"{rel.shap_explanations.status.value}."
                )

    if not pre_cards and not post_cards:
        rel_notices.append(
            "No M4 reliability or explainability assessments were recorded for this run."
        )

    reliability_section = ReliabilityExplainabilitySectionView(
        pre_selection_evidence=tuple(pre_cards),
        post_selection_evidence=tuple(post_cards),
        shap_global_features=tuple(shap_global),
        shap_local_explanations=tuple(shap_local),
        shap_caveat=shap_caveat,
        calibration_bins=tuple(cal_bins),
        perturbation_outcomes=tuple(pert_outcomes),
        limitations=tuple(dict.fromkeys(rel_limitations)),
        warnings=tuple(dict.fromkeys(rel_warnings)),
        availability_notices=tuple(dict.fromkeys(rel_notices)),
    )

    navigation = RunNavigationTarget(
        run_id=run_id,
        results_available=bool(dev_val_metrics or final_test_metrics or comparable_rows),
        report_available=rep_available,
        report_artifact_id=rep_art_id,
        artifact_available=(
            artifact_summary.verified if artifact_summary is not None else False
        ),
        artifact_id=artifact_summary.artifact_id if artifact_summary is not None else None,
        artifact_state=(
            artifact_summary.lifecycle_state if artifact_summary is not None else None
        ),
    )

    return ResultsDashboardView(
        run_summary=run_summary,
        model_performance=model_performance,
        candidate_comparison=candidate_comparison,
        hpo_history=hpo_history,
        reliability_explainability=reliability_section,
        navigation=navigation,
    )
