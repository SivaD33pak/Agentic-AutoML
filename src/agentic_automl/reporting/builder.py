"""M5.3 — Deterministic 10-section ExperimentReport builder and HTML/JSON renderers."""

from __future__ import annotations

import html
import uuid
from typing import Any

from agentic_automl.contracts import serialize_contract_json
from agentic_automl.evaluation import DiagnosticStatus
from agentic_automl.reporting.schemas import (
    ConsistencyCheckResult,
    EvidenceBundle,
    EvidenceIssueSeverity,
    ExperimentReport,
    ReportSectionPresence,
    ReportStatus,
)
from agentic_automl.reporting.settings import ReportingSettings
from agentic_automl.training import TrainingJobStatus


class ReportBuilder:
    """Builds the canonical 10-section ExperimentReport strictly from validated evidence."""

    def __init__(self, settings: ReportingSettings | None = None) -> None:
        self._settings = settings if settings is not None else ReportingSettings()

    def build(
        self,
        bundle: EvidenceBundle,
        *,
        consistency_check: ConsistencyCheckResult,
        report_version: int = 1,
        supersedes_report_id: str | None = None,
    ) -> ExperimentReport:
        sel = bundle.selection_record
        ft = bundle.final_test_result
        prof = bundle.dataset_profile
        task = bundle.task_assessment

        # 1. Executive Summary
        exec_summary: dict[str, Any] = {
            "run_id": bundle.run_id,
            "workflow_status": bundle.workflow_status,
            "total_training_candidates": len(bundle.training_results),
            "hpo_studies_count": len(bundle.hpo_summaries),
            "selected_candidate_id": sel.selected_candidate_id if sel else None,
            "selected_estimator_id": sel.selected_estimator_id if sel else None,
            "selection_outcome": sel.outcome_status.value if sel else "not_run",
            "primary_metric": (
                sel.policy.primary_metric
                if sel
                else (
                    bundle.training_results[0].metric_identity.metric_name
                    if bundle.training_results and bundle.training_results[0].metric_identity
                    else None
                )
            ),
            "final_test_evaluated": bool(ft is not None and ft.test_metrics is not None),
        }

        # 2. Dataset & Task
        dataset_and_task: dict[str, Any] | None = None
        if prof is not None or task is not None:
            dataset_and_task = {}
            if prof is not None:
                dataset_and_task["dataset_id"] = prof.dataset_reference.dataset_id
                dataset_and_task["dataset_version"] = prof.dataset_reference.dataset_version
                dataset_and_task["fingerprint_sha256"] = prof.dataset_reference.fingerprint_sha256
                dataset_and_task["row_count"] = prof.row_count
                dataset_and_task["column_count"] = prof.column_count
                dataset_and_task["confirmed_target_column"] = prof.confirmed_target_column
                dataset_and_task["schema_accuracy"] = prof.schema_accuracy.label.value
                dataset_and_task["overall_missing_pct"] = prof.missingness.overall_missing_pct
                dataset_and_task["leakage_indicator_count"] = len(prof.leakage_indicators)
            if task is not None:
                dataset_and_task["task_type"] = task.task_interpretation.task_type.value
                dataset_and_task["complexity_level"] = task.complexity.level.value
                dataset_and_task["uncertainty_level"] = task.uncertainty.level.value
                dataset_and_task["planning_readiness"] = task.planning_readiness.value

        # 3. Experiment Overview
        experiment_overview: dict[str, Any] | None = None
        if bundle.training_results or bundle.pipeline_specs:
            completed_n = sum(
                1
                for tr in bundle.training_results
                if tr.status
                in {TrainingJobStatus.SUCCEEDED, TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE}
            )
            poor_n = sum(
                1
                for tr in bundle.training_results
                if tr.status == TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE
            )
            failed_n = len(bundle.training_results) - completed_n
            experiment_overview = {
                "candidate_count": len(bundle.training_results),
                "completed_count": completed_n,
                "poor_performance_count": poor_n,
                "failed_or_incomplete_count": failed_n,
                "candidates": [
                    {
                        "candidate_id": tr.candidate_id,
                        "estimator_id": tr.estimator_id,
                        "is_baseline": tr.is_baseline,
                        "status": tr.status.value,
                        "partition": "validation",
                        "validation_primary_metric": (
                            tr.metric_identity.metric_name if tr.metric_identity else None
                        ),
                        "validation_primary_score": (
                            tr.validation_metrics.primary_score if tr.validation_metrics else None
                        ),
                        "validation_metrics": (
                            tr.validation_metrics.metrics if tr.validation_metrics else {}
                        ),
                        "validation_protocol": (
                            tr.split_manifest.strategy.value if tr.split_manifest else None
                        ),
                        "duration_seconds": tr.duration_seconds,
                    }
                    for tr in bundle.training_results
                ],
            }

        # 4. Candidate Comparison & Selection Rationale
        comparison_and_selection: dict[str, Any] | None = None
        if sel is not None:
            comparison_and_selection = {
                "selection_record_id": sel.selection_record_id,
                "outcome_status": sel.outcome_status.value,
                "selected_candidate_id": sel.selected_candidate_id,
                "selected_estimator_id": sel.selected_estimator_id,
                "locked_config_hash": sel.locked_config_hash,
                "primary_metric": sel.policy.primary_metric,
                "direction": sel.policy.direction.value,
                "reliability_mode": sel.policy.reliability_mode.value,
                "tie_detected": sel.tie_detected,
                "tie_breaker_used": sel.tie_breaker_used.value if sel.tie_breaker_used else None,
                "selection_rationale": sel.selection_rationale,
                "comparison_table": [
                    entry.model_dump(mode="json") for entry in sel.comparison_table
                ],
                "eligibility_decisions": [
                    d.model_dump(mode="json") for d in sel.eligibility_decisions
                ],
            }

        # 5. Hyperparameter Optimization
        hpo_section: dict[str, Any] | None = None
        if bundle.hpo_summaries:
            hpo_section = {
                "studies": [
                    {
                        "study_name": h.study_name,
                        "base_candidate_id": h.base_candidate_id,
                        "estimator_id": h.estimator_id,
                        "sampler": h.sampler.value,
                        "pruning_applied": h.pruning_applied,
                        "primary_metric": h.primary_metric,
                        "direction": h.direction.value,
                        "total_trials_run": h.total_trials_run,
                        "completed_count": h.completed_count,
                        "poor_performance_count": h.poor_performance_count,
                        "failed_count": h.failed_count,
                        "pruned_count": h.pruned_count,
                        "timed_out_count": h.timed_out_count,
                        "invalid_config_count": h.invalid_config_count,
                        "best_candidate_id": h.best_candidate_id,
                        "best_objective_value": h.best_objective_value,
                        "best_params": h.best_params,
                        "duration_seconds": h.duration_seconds,
                        "budget_exhausted_reason": h.budget_exhausted_reason,
                    }
                    for h in bundle.hpo_summaries
                ]
            }

        # 6. Final Model Performance (strictly separated from validation)
        final_evaluated = bool(ft is not None and ft.test_metrics is not None)
        final_perf: dict[str, Any] | None = None
        if final_evaluated and ft is not None and ft.test_metrics is not None:
            final_msg = (
                f"Final-test evaluation completed on untouched test partition "
                f"({ft.test_rows} test rows) under M3 authorization '{ft.authorization_id}'."
            )
            final_perf = {
                "partition": "final_test",
                "authorization_id": ft.authorization_id,
                "selection_record_id": ft.selection_record_id,
                "candidate_id": ft.candidate_id,
                "pipeline_config_hash": ft.pipeline_config_hash,
                "primary_metric": ft.test_metrics.primary_metric_name,
                "primary_score": ft.test_metrics.primary_score,
                "metrics": ft.test_metrics.metrics,
                "unavailable_metrics": ft.test_metrics.unavailable_metrics,
                "test_rows": ft.test_rows,
                "train_dev_rows": ft.train_dev_rows,
                "status": ft.status.value,
                "duration_seconds": ft.duration_seconds,
            }
        elif ft is not None:
            final_msg = (
                f"Final-test evaluation attempted under M3 authorization '{ft.authorization_id}' "
                f"but ended with status '{ft.status.value}'."
            )
            final_perf = {
                "partition": "final_test",
                "authorization_id": ft.authorization_id,
                "status": ft.status.value,
                "error": ft.error.message if ft.error else None,
            }
        else:
            final_msg = (
                "Final test evaluation was NOT run for this workflow; only development/validation "
                "results are reported above."
            )

        # 7. Reliability & Explainability
        rel_section: dict[str, Any] | None = None
        if bundle.reliability_results:
            assessments: list[dict[str, Any]] = []
            for rel in bundle.reliability_results:
                entry: dict[str, Any] = {
                    "assessment_id": rel.assessment_id,
                    "candidate_id": rel.candidate_id,
                    "stage": rel.stage.value,
                    "partition_used": rel.partition_used.value,
                    "overall_status": rel.overall_status.value,
                    "caveats": list(rel.caveats),
                    "limitations": list(rel.limitations),
                    "warnings": list(rel.warnings),
                }
                if rel.robustness is not None:
                    entry["robustness"] = {
                        "status": rel.robustness.status.value,
                        "sample_rows": rel.robustness.sample_rows,
                        "max_metric_degradation": rel.robustness.max_metric_degradation,
                    }
                if rel.stability is not None:
                    entry["stability"] = {
                        "status": rel.stability.status.value,
                        "repeatability_exact_match_rate": (
                            rel.stability.repeatability_exact_match_rate
                        ),
                        "bootstrap_metric_mean": rel.stability.bootstrap_metric_mean,
                        "bootstrap_metric_std": rel.stability.bootstrap_metric_std,
                    }
                if rel.calibration is not None:
                    entry["calibration"] = {
                        "status": rel.calibration.status.value,
                        "applicable": rel.calibration.applicable,
                        "brier_score": rel.calibration.brier_score,
                        "expected_calibration_error": rel.calibration.expected_calibration_error,
                        "reason": rel.calibration.reason,
                    }
                if rel.shap_explanations is not None:
                    entry["shap"] = {
                        "status": rel.shap_explanations.status.value,
                        "applicable": rel.shap_explanations.applicable,
                        "explainer_type": rel.shap_explanations.explainer_type,
                        "background_sample_count": rel.shap_explanations.background_sample_count,
                        "explained_sample_count": rel.shap_explanations.explained_sample_count,
                        "sensitive_columns_redacted": (
                            rel.shap_explanations.sensitive_columns_redacted
                        ),
                        "caveat": rel.shap_explanations.caveat,
                        "top_features": [
                            f.model_dump(mode="json")
                            for f in rel.shap_explanations.global_importance[
                                : self._settings.max_explanation_features
                            ]
                        ],
                        "local_explanations": [
                            loc.model_dump(mode="json")
                            for loc in rel.shap_explanations.local_explanations[
                                : self._settings.max_local_explanations
                            ]
                        ],
                    }
                assessments.append(entry)
            rel_section = {"assessments": assessments}

        # 8. Limitations, Warnings & Incomplete Work
        warnings_list: list[str] = []
        limitations_list: list[str] = []
        incomplete_items: list[str] = []

        for iss in consistency_check.issues:
            if iss.severity == EvidenceIssueSeverity.ERROR:
                incomplete_items.append(f"[{iss.source_domain}] {iss.message}")
            elif iss.severity == EvidenceIssueSeverity.WARNING:
                warnings_list.append(f"[{iss.source_domain}] {iss.message}")
        for tr in bundle.training_results:
            if tr.status not in {
                TrainingJobStatus.SUCCEEDED,
                TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE,
            }:
                incomplete_items.append(
                    f"Candidate '{tr.candidate_id}' failed with '{tr.status.value}'"
                )
            elif tr.status == TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE:
                warnings_list.append(
                    f"Candidate '{tr.candidate_id}' completed with poor performance: "
                    f"{tr.diagnostics.poor_performance_reason}"
                )
            warnings_list.extend(tr.diagnostics.warnings)
        for rel in bundle.reliability_results:
            limitations_list.extend(rel.limitations)
            if rel.overall_status in {
                DiagnosticStatus.UNSUPPORTED,
                DiagnosticStatus.INCONCLUSIVE,
            }:
                incomplete_items.append(
                    f"M4 {rel.stage.value} for '{rel.candidate_id}': {rel.overall_status.value}"
                )
        if not final_evaluated:
            incomplete_items.append(final_msg)

        limitations_and_warnings = {
            "warnings": list(dict.fromkeys(warnings_list)),
            "limitations": list(dict.fromkeys(limitations_list)),
            "incomplete_or_failed_work": list(dict.fromkeys(incomplete_items)),
        }

        # 9. Reproducibility & Provenance
        env_versions: dict[str, str] = {}
        seeds: list[int] = []
        split_ids: list[str] = []
        for tr in bundle.training_results:
            if tr.environment_versions and not env_versions:
                env_versions = dict(tr.environment_versions)
            seeds.append(tr.random_seed)
            if tr.split_manifest is not None:
                split_ids.append(tr.split_manifest.split_id)
        if ft is not None and ft.environment_versions and not env_versions:
            env_versions = dict(ft.environment_versions)

        reproducibility = {
            "run_id": bundle.run_id,
            "correlation_id": bundle.correlation_id,
            "dataset_reference": (
                prof.dataset_reference.model_dump(mode="json")
                if prof
                else (sel.dataset_reference.model_dump(mode="json") if sel else None)
            ),
            "privacy_decision": (
                bundle.privacy_decision.model_dump(mode="json") if bundle.privacy_decision else None
            ),
            "random_seeds_observed": sorted(set(seeds)),
            "split_ids_observed": sorted(dict.fromkeys(split_ids)),
            "environment_versions": env_versions,
            "schema_version": self._settings.schema_version,
            "template_version": self._settings.template_version,
        }

        if not consistency_check.passed:
            report_status = ReportStatus.INCONSISTENT
        elif any(i.severity == EvidenceIssueSeverity.WARNING for i in consistency_check.issues):
            report_status = (
                ReportStatus.PARTIAL
                if sel is None or not bundle.training_results
                else ReportStatus.COMPLETE_WITH_WARNINGS
            )
        elif sel is None or not bundle.training_results:
            report_status = ReportStatus.PARTIAL
        else:
            report_status = ReportStatus.COMPLETE

        presence = ReportSectionPresence(
            executive_summary=True,
            dataset_and_task=dataset_and_task is not None,
            experiment_overview=experiment_overview is not None,
            comparison_and_selection=comparison_and_selection is not None,
            hyperparameter_optimization=hpo_section is not None,
            final_model_performance=final_perf is not None,
            reliability_and_explainability=rel_section is not None,
            limitations_and_warnings=True,
            reproducibility_and_provenance=True,
            artifacts_and_references=True,
        )

        return ExperimentReport(
            report_id=f"rep_{uuid.uuid4().hex[:12]}",
            report_version=report_version,
            supersedes_report_id=supersedes_report_id,
            run_id=bundle.run_id,
            correlation_id=bundle.correlation_id,
            schema_version=self._settings.schema_version,
            template_version=self._settings.template_version,
            report_status=report_status,
            sections_present=presence,
            executive_summary=exec_summary,
            dataset_and_task=dataset_and_task,
            experiment_overview=experiment_overview,
            comparison_and_selection=comparison_and_selection,
            hyperparameter_optimization=hpo_section,
            final_test_evaluated=final_evaluated,
            final_test_status_message=final_msg,
            final_model_performance=final_perf,
            reliability_and_explainability=rel_section,
            limitations_and_warnings=limitations_and_warnings,
            reproducibility_and_provenance=reproducibility,
            source_references=bundle.source_references,
            artifact_references=bundle.artifact_references,
            consistency_check=consistency_check,
        )


def render_report_json(report: ExperimentReport) -> str:
    """Render ExperimentReport as deterministic F3-compatible machine-readable JSON."""
    return serialize_contract_json(report)


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _fmt_score(val: Any) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, float):
        return f"{val:.4f}"
    return _esc(val)


def render_report_html(report: ExperimentReport) -> str:
    """Render self-contained XSS-safe HTML5 report preserving validation vs final-test labels."""
    parts: list[str] = [
        "<!DOCTYPE html>",
        "<html lang=\"en\">",
        "<head>",
        "<meta charset=\"utf-8\">",
        f"<title>Agentic AutoML Report — {_esc(report.run_id)}</title>",
        "<style>",
        (
            "body{font-family:system-ui,-apple-system,sans-serif;max-width:1080px;"
            "margin:2rem auto;padding:0 1rem;color:#1f2937;line-height:1.5}"
        ),
        (
            "h1,h2,h3{color:#111827} section{margin:1.75rem 0;padding:1rem 1.25rem;"
            "border:1px solid #e5e7eb;border-radius:8px;background:#fff}"
        ),
        (
            "table{width:100%;border-collapse:collapse;margin:.75rem 0} "
            "th,td{border:1px solid #e5e7eb;padding:.45rem .6rem;text-align:left;font-size:.9rem}"
        ),
        (
            "th{background:#f9fafb} .badge{display:inline-block;padding:.15rem .5rem;"
            "border-radius:999px;font-size:.8rem;font-weight:600;background:#eef2ff;color:#3730a3}"
        ),
        (
            ".warn{background:#fffbeb;border-color:#fde68a} "
            ".test-card{background:#f0fdf4;border-color:#bbf7d0}"
        ),
        "</style>",
        "</head>",
        "<body>",
        (
            "<h1>Agentic AutoML Experiment Report "
            f"<span class=\"badge\">{_esc(report.report_status.value)}</span></h1>"
        ),
        (
            f"<p><strong>Report ID:</strong> <code>{_esc(report.report_id)}</code> "
            f"(v{report.report_version}) | "
            f"<strong>Run ID:</strong> <code>{_esc(report.run_id)}</code></p>"
        ),
    ]

    # 1. Executive Summary
    parts.append("<section><h2>1. Executive Summary</h2><ul>")
    for k, v in report.executive_summary.items():
        parts.append(f"<li><strong>{_esc(k)}:</strong> {_esc(v)}</li>")
    parts.append("</ul>")
    if (
        report.narrative
        and report.narrative.grounded
        and report.narrative.executive_summary_narrative
    ):
        parts.append(
            f"<p><em>Grounded Narrative ({_esc(report.narrative.provider_model)}):</em> "
            f"{_esc(report.narrative.executive_summary_narrative)}</p>"
        )
    parts.append("</section>")

    # 2. Dataset & Task
    if report.dataset_and_task is not None:
        parts.append("<section><h2>2. Dataset and Task</h2><ul>")
        for k, v in report.dataset_and_task.items():
            parts.append(f"<li><strong>{_esc(k)}:</strong> {_esc(v)}</li>")
        parts.append("</ul></section>")

    # 3. Experiment Overview (Development / Validation Only)
    if report.experiment_overview is not None:
        parts.append(
            "<section><h2>3. Experiment Overview (Development / Validation Partition)</h2>"
        )
        parts.append(
            "<table><thead><tr><th>Candidate</th><th>Estimator</th><th>Baseline</th>"
            "<th>Status</th><th>Partition</th><th>Primary Metric</th>"
            "<th>Score</th><th>Duration (s)</th></tr></thead><tbody>"
        )
        for c in report.experiment_overview.get("candidates", []):
            parts.append(
                "<tr>"
                f"<td><code>{_esc(c['candidate_id'])}</code></td>"
                f"<td>{_esc(c['estimator_id'])}</td>"
                f"<td>{_esc(c['is_baseline'])}</td>"
                f"<td>{_esc(c['status'])}</td>"
                f"<td>{_esc(c['partition'])}</td>"
                f"<td>{_esc(c['validation_primary_metric'])}</td>"
                f"<td>{_fmt_score(c['validation_primary_score'])}</td>"
                f"<td>{_fmt_score(c['duration_seconds'])}</td>"
                "</tr>"
            )
        parts.append("</tbody></table></section>")

    # 4. Comparison & Selection
    if report.comparison_and_selection is not None:
        cs = report.comparison_and_selection
        parts.append("<section><h2>4. Candidate Comparison and Selection Rationale</h2>")
        parts.append(
            f"<p><strong>Outcome:</strong> {_esc(cs['outcome_status'])} | "
            f"<strong>Selected Candidate:</strong> "
            f"<code>{_esc(cs['selected_candidate_id'])}</code></p>"
        )
        parts.append(f"<p>{_esc(cs['selection_rationale'])}</p>")
        parts.append("</section>")

    # 5. Hyperparameter Optimization
    if report.hyperparameter_optimization is not None:
        parts.append("<section><h2>5. Hyperparameter Optimization (M2)</h2>")
        for st in report.hyperparameter_optimization.get("studies", []):
            parts.append(
                f"<p><strong>Study:</strong> <code>{_esc(st['study_name'])}</code> | "
                f"<strong>Sampler:</strong> {_esc(st['sampler'])} | "
                f"<strong>Trials:</strong> {_esc(st['total_trials_run'])} "
                f"(completed={_esc(st['completed_count'])}, "
                f"failed={_esc(st['failed_count'])}, "
                f"pruned={_esc(st['pruned_count'])}) | "
                f"<strong>Best Score:</strong> {_fmt_score(st['best_objective_value'])}</p>"
            )
        parts.append("</section>")

    # 6. Final Model Performance
    cls_name = "test-card" if report.final_test_evaluated else "warn"
    parts.append(
        f"<section class=\"{cls_name}\">"
        "<h2>6. Final Model Performance (Untouched Final Test)</h2>"
    )
    parts.append(f"<p>{_esc(report.final_test_status_message)}</p>")
    if report.final_model_performance is not None:
        parts.append("<ul>")
        for k, v in report.final_model_performance.items():
            parts.append(f"<li><strong>{_esc(k)}:</strong> {_esc(v)}</li>")
        parts.append("</ul>")
    parts.append("</section>")

    # 7. Reliability & Explainability
    if report.reliability_and_explainability is not None:
        parts.append("<section><h2>7. Reliability and Explainability (M4)</h2>")
        for a in report.reliability_and_explainability.get("assessments", []):
            parts.append(
                f"<h3>Candidate <code>{_esc(a['candidate_id'])}</code> — "
                f"{_esc(a['stage'])} ({_esc(a['overall_status'])})</h3>"
            )
            if "shap" in a and a["shap"].get("top_features"):
                parts.append(f"<p><em>{_esc(a['shap']['caveat'])}</em></p><ul>")
                for feat in a["shap"]["top_features"][:10]:
                    parts.append(
                        f"<li>{_esc(feat['feature_name'])}: "
                        f"{_fmt_score(feat['importance_or_value'])}</li>"
                    )
                parts.append("</ul>")
        parts.append("</section>")

    # 8. Limitations & Warnings
    parts.append("<section class=\"warn\"><h2>8. Limitations, Warnings, and Incomplete Work</h2>")
    for bucket in ("warnings", "limitations", "incomplete_or_failed_work"):
        vals = report.limitations_and_warnings.get(bucket, [])
        if vals:
            parts.append(f"<h3>{_esc(bucket)}</h3><ul>")
            for item in vals:
                parts.append(f"<li>{_esc(item)}</li>")
            parts.append("</ul>")
    parts.append("</section>")

    # 9. Reproducibility & Provenance
    parts.append("<section><h2>9. Reproducibility and Provenance</h2><ul>")
    for k, v in report.reproducibility_and_provenance.items():
        parts.append(f"<li><strong>{_esc(k)}:</strong> {_esc(v)}</li>")
    parts.append("</ul></section>")

    # 10. Artifacts & Experiment References
    parts.append("<section><h2>10. Artifacts and Experiment References</h2>")
    parts.append(f"<p><strong>Authoritative Sources:</strong> {len(report.source_references)} | "
                 f"<strong>Artifact References:</strong> {len(report.artifact_references)}</p><ul>")
    for ref in report.artifact_references:
        parts.append(
            f"<li><code>{_esc(ref.artifact_id)}</code> [{_esc(ref.kind.value)}] "
            f"{_esc(ref.logical_name)} -> {_esc(ref.logical_locator)}</li>"
        )
    parts.append("</ul></section></body></html>")
    return "\n".join(parts)
