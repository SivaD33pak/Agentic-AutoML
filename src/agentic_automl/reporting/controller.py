"""M5 — ReportController orchestrating collect -> validate -> build -> narrative -> render."""

from __future__ import annotations

from collections.abc import Sequence

from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import (
    ArtifactKind,
    ArtifactReference,
    CorrelationId,
    ErrorCategory,
    PrivacyDecisionReference,
    RunContext,
    RunId,
)
from agentic_automl.data import DatasetProfile, TaskUnderstandingAssessment
from agentic_automl.evaluation import ReliabilityAssessmentResult, SelectionRecord
from agentic_automl.hpo import HPOSummaryResult
from agentic_automl.llm import LLMProvider
from agentic_automl.pipelines import PipelineSpecification
from agentic_automl.reporting.builder import (
    ReportBuilder,
    render_report_html,
    render_report_json,
)
from agentic_automl.reporting.collector import ResultCollector
from agentic_automl.reporting.narrative import GroundedNarrativeGenerator
from agentic_automl.reporting.schemas import (
    ExternalHistorySource,
    RenderedReportOutput,
    ReportingError,
    ReportingErrorCode,
    ReportStatus,
    make_reporting_error,
)
from agentic_automl.reporting.settings import ReportingSettings
from agentic_automl.reporting.validator import EvidenceValidator, ReportConsistencyChecker
from agentic_automl.sandbox import SandboxExecutionResult
from agentic_automl.storage import atomic_write_text, sha256_bytes
from agentic_automl.training import FinalTestEvaluationResult, TrainingResult


class ReportController:
    """Authoritative M5 reporting entrypoint producing traceable HTML & JSON outputs."""

    def __init__(
        self,
        settings: ReportingSettings | None = None,
        collector: ResultCollector | None = None,
        validator: EvidenceValidator | None = None,
        builder: ReportBuilder | None = None,
        consistency_checker: ReportConsistencyChecker | None = None,
        llm_provider: LLMProvider | None = None,
    ) -> None:
        self._settings = settings if settings is not None else ReportingSettings()
        self._collector = collector if collector is not None else ResultCollector()
        self._validator = validator if validator is not None else EvidenceValidator()
        self._builder = builder if builder is not None else ReportBuilder(self._settings)
        self._checker = (
            consistency_checker
            if consistency_checker is not None
            else ReportConsistencyChecker()
        )
        self._narrative = GroundedNarrativeGenerator(llm_provider)

    def generate_report(
        self,
        *,
        run_id: RunId,
        correlation_id: CorrelationId,
        run_context: RunContext | None = None,
        workflow_status: str = "completed",
        dataset_profile: DatasetProfile | None = None,
        task_assessment: TaskUnderstandingAssessment | None = None,
        privacy_decision: PrivacyDecisionReference | None = None,
        pipeline_specs: Sequence[PipelineSpecification] = (),
        sandbox_results: Sequence[SandboxExecutionResult] = (),
        training_results: Sequence[TrainingResult] = (),
        hpo_summaries: Sequence[HPOSummaryResult] = (),
        selection_record: SelectionRecord | None = None,
        final_test_result: FinalTestEvaluationResult | None = None,
        reliability_results: Sequence[ReliabilityAssessmentResult] = (),
        artifact_references: Sequence[ArtifactReference] = (),
        external_history: ExternalHistorySource | None = None,
        report_version: int = 1,
        supersedes_report_id: str | None = None,
        enable_narrative: bool | None = None,
        workspace: ManagedWorkspace | None = None,
    ) -> RenderedReportOutput:
        bundle = self._collector.collect(
            run_id=run_id,
            correlation_id=correlation_id,
            run_context=run_context,
            workflow_status=workflow_status,
            dataset_profile=dataset_profile,
            task_assessment=task_assessment,
            privacy_decision=privacy_decision,
            pipeline_specs=pipeline_specs,
            sandbox_results=sandbox_results,
            training_results=training_results,
            hpo_summaries=hpo_summaries,
            selection_record=selection_record,
            final_test_result=final_test_result,
            reliability_results=reliability_results,
            artifact_references=artifact_references,
            external_history=external_history,
        )
        val_res = self._validator.validate(bundle)
        report = self._builder.build(
            bundle,
            consistency_check=val_res,
            report_version=report_version,
            supersedes_report_id=supersedes_report_id,
        )

        use_narrative = (
            enable_narrative
            if enable_narrative is not None
            else self._settings.enable_llm_narrative
        )
        if use_narrative:
            nar = self._narrative.generate(report, privacy_decision=bundle.privacy_decision)
            report = report.model_copy(update={"narrative": nar})

        final_check = self._checker.check(report, bundle)
        new_status = report.report_status if final_check.passed else ReportStatus.INCONSISTENT
        report = report.model_copy(
            update={"consistency_check": final_check, "report_status": new_status}
        )

        json_content = render_report_json(report)
        html_content = render_report_html(report)
        if len(html_content.encode("utf-8")) > self._settings.max_html_bytes:
            raise ReportingError(
                make_reporting_error(
                    ReportingErrorCode.RENDER_FAILED,
                    "Rendered HTML report exceeds configured max_html_bytes limit",
                    category=ErrorCategory.RESOURCE,
                )
            )

        html_ref: ArtifactReference | None = None
        json_ref: ArtifactReference | None = None
        if workspace is not None:
            rep_base = (
                f"artifacts/reports/{report.run_id}_{report.report_id}_v{report.report_version}"
            )
            html_rel = f"{rep_base}.html"
            json_rel = f"{rep_base}.json"
            h_out = atomic_write_text(workspace, html_rel, html_content)
            j_out = atomic_write_text(workspace, json_rel, json_content)
            if not h_out.ok or not j_out.ok:
                raise ReportingError(
                    make_reporting_error(
                        ReportingErrorCode.RENDER_FAILED,
                        "Failed to persist rendered report files to managed workspace",
                        category=ErrorCategory.PERSISTENCE,
                    )
                )
            html_ref = ArtifactReference(
                artifact_id=f"art_{report.report_id}_html",
                kind=ArtifactKind.REPORT_HTML,
                logical_name=f"{report.report_id}.html",
                artifact_version=f"{report.report_version}.0",
                run_id=report.run_id,
                checksum=sha256_bytes(html_content.encode("utf-8")),
                logical_locator=html_rel,
            )
            json_ref = ArtifactReference(
                artifact_id=f"art_{report.report_id}_json",
                kind=ArtifactKind.REPORT_JSON,
                logical_name=f"{report.report_id}.json",
                artifact_version=f"{report.report_version}.0",
                run_id=report.run_id,
                checksum=sha256_bytes(json_content.encode("utf-8")),
                logical_locator=json_rel,
            )

        return RenderedReportOutput(
            report=report,
            html_content=html_content,
            json_content=json_content,
            html_artifact_ref=html_ref,
            json_artifact_ref=json_ref,
        )
