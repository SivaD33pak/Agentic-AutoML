"""M5.1 — Authoritative evidence collection & schema normalization across domains."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from agentic_automl.contracts import (
    ArtifactReference,
    CorrelationId,
    PrivacyDecisionReference,
    RunContext,
    RunId,
)
from agentic_automl.data import DatasetProfile, TaskUnderstandingAssessment
from agentic_automl.evaluation import ReliabilityAssessmentResult, SelectionRecord
from agentic_automl.hpo import HPOSummaryResult
from agentic_automl.pipelines import PipelineSpecification
from agentic_automl.reporting.schemas import (
    EvidenceBundle,
    EvidenceIssue,
    EvidenceIssueSeverity,
    ExternalHistorySource,
    ReportSourceReference,
)
from agentic_automl.sandbox import SandboxExecutionResult
from agentic_automl.training import FinalTestEvaluationResult, TrainingResult


class ResultCollector:
    """Collects authoritative domain outputs without altering or inventing values."""

    def collect(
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
    ) -> EvidenceBundle:
        issues: list[EvidenceIssue] = []
        sources: list[ReportSourceReference] = []
        all_artifacts: list[ArtifactReference] = list(artifact_references)
        ext_meta: dict[str, Any] = {}

        if run_context is not None:
            sources.append(
                ReportSourceReference(
                    source_domain="F3",
                    record_kind="run_context",
                    record_id=run_context.run_id,
                    schema_name=run_context.metadata.schema_name,
                    config_hash=run_context.config_reference.config_hash,
                )
            )
            if privacy_decision is None:
                privacy_decision = run_context.privacy_decision

        if dataset_profile is None:
            issues.append(
                EvidenceIssue(
                    code="M5.MISSING_D2_PROFILE",
                    severity=EvidenceIssueSeverity.WARNING,
                    source_domain="D2",
                    message="DatasetProfile is missing; dataset summary section will be omitted",
                )
            )
        else:
            sources.append(
                ReportSourceReference(
                    source_domain="D2",
                    record_kind="dataset_profile",
                    record_id=dataset_profile.profile_id,
                    schema_name=dataset_profile.metadata.schema_name,
                    config_hash=dataset_profile.dataset_reference.fingerprint_sha256,
                )
            )

        if task_assessment is None:
            issues.append(
                EvidenceIssue(
                    code="M5.MISSING_D3_TASK",
                    severity=EvidenceIssueSeverity.WARNING,
                    source_domain="D3",
                    message="TaskUnderstandingAssessment is missing; task details incomplete",
                )
            )
        else:
            sources.append(
                ReportSourceReference(
                    source_domain="D3",
                    record_kind="task_assessment",
                    record_id=task_assessment.assessment_id,
                    schema_name=task_assessment.metadata.schema_name,
                )
            )

        for spec in pipeline_specs:
            sources.append(
                ReportSourceReference(
                    source_domain="P1",
                    record_kind="pipeline_specification",
                    record_id=spec.candidate_id,
                    schema_name=spec.metadata.schema_name,
                    config_hash=spec.config_hash(),
                )
            )

        for sbx in sandbox_results:
            sources.append(
                ReportSourceReference(
                    source_domain="P4",
                    record_kind="sandbox_execution_result",
                    record_id=sbx.candidate_id,
                    schema_name=sbx.metadata.schema_name,
                )
            )
            all_artifacts.extend(sbx.artifact_references)

        for tr in training_results:
            sources.append(
                ReportSourceReference(
                    source_domain="M1",
                    record_kind="training_result",
                    record_id=tr.candidate_id,
                    schema_name=tr.metadata.schema_name,
                    config_hash=tr.pipeline_config_hash,
                )
            )
            all_artifacts.extend(tr.artifact_references)

        for hpo in hpo_summaries:
            sources.append(
                ReportSourceReference(
                    source_domain="M2",
                    record_kind="hpo_summary",
                    record_id=hpo.study_name,
                    schema_name=hpo.metadata.schema_name,
                )
            )

        if selection_record is None:
            issues.append(
                EvidenceIssue(
                    code="M5.MISSING_M3_SELECTION",
                    severity=EvidenceIssueSeverity.WARNING,
                    source_domain="M3",
                    message="SelectionRecord is absent; no candidate selection recorded",
                )
            )
        else:
            sources.append(
                ReportSourceReference(
                    source_domain="M3",
                    record_kind="selection_record",
                    record_id=selection_record.selection_record_id,
                    schema_name=selection_record.metadata.schema_name,
                    config_hash=selection_record.locked_config_hash,
                )
            )
            if final_test_result is None and selection_record.final_test_result is not None:
                final_test_result = selection_record.final_test_result

        if final_test_result is not None:
            sources.append(
                ReportSourceReference(
                    source_domain="M1",
                    record_kind="final_test_result",
                    record_id=final_test_result.authorization_id,
                    schema_name=final_test_result.metadata.schema_name,
                    config_hash=final_test_result.pipeline_config_hash,
                )
            )

        for rel in reliability_results:
            sources.append(
                ReportSourceReference(
                    source_domain="M4",
                    record_kind=f"reliability_{rel.stage.value}",
                    record_id=rel.assessment_id,
                    schema_name=rel.metadata.schema_name,
                    config_hash=rel.pipeline_config_hash,
                )
            )

        if external_history is not None:
            try:
                ext_refs = external_history.list_artifact_references(run_id)
                all_artifacts.extend(ext_refs)
            except Exception as exc:
                issues.append(
                    EvidenceIssue(
                        code="M5.EXTERNAL_E1_ARTIFACTS_FAILED",
                        severity=EvidenceIssueSeverity.WARNING,
                        source_domain="E1",
                        message=(
                            f"External history artifact lookup failed: {type(exc).__name__}"
                        ),
                    )
                )
            try:
                raw_meta: Mapping[str, Any] | None = external_history.get_run_metadata(run_id)
                if raw_meta is not None:
                    ext_meta = dict(raw_meta)
            except Exception as exc:
                issues.append(
                    EvidenceIssue(
                        code="M5.EXTERNAL_E1_META_FAILED",
                        severity=EvidenceIssueSeverity.WARNING,
                        source_domain="E1",
                        message=(
                            f"External history metadata lookup failed: {type(exc).__name__}"
                        ),
                    )
                )

        # Deduplicate ArtifactReference entries preserving order by artifact_id.
        dedup_artifacts: dict[str, ArtifactReference] = {}
        for ref in all_artifacts:
            dedup_artifacts[ref.artifact_id] = ref

        return EvidenceBundle(
            run_id=run_id,
            correlation_id=correlation_id,
            run_context=run_context,
            workflow_status=workflow_status,
            dataset_profile=dataset_profile,
            task_assessment=task_assessment,
            privacy_decision=privacy_decision,
            pipeline_specs=tuple(pipeline_specs),
            sandbox_results=tuple(sandbox_results),
            training_results=tuple(training_results),
            hpo_summaries=tuple(hpo_summaries),
            selection_record=selection_record,
            final_test_result=final_test_result,
            reliability_results=tuple(reliability_results),
            artifact_references=tuple(dedup_artifacts.values()),
            external_run_metadata=ext_meta,
            issues=tuple(issues),
            source_references=tuple(sources),
        )
