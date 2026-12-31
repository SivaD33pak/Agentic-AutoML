"""Section 06 M5 Traceable HTML & JSON Results Reporting (XIV-109–XIV-113)."""

from agentic_automl.reporting.builder import (
    ReportBuilder,
    render_report_html,
    render_report_json,
)
from agentic_automl.reporting.collector import ResultCollector
from agentic_automl.reporting.controller import ReportController
from agentic_automl.reporting.narrative import GroundedNarrativeGenerator
from agentic_automl.reporting.schemas import (
    ConsistencyCheckResult,
    EvidenceBundle,
    EvidenceIssue,
    EvidenceIssueSeverity,
    ExperimentReport,
    ExternalHistorySource,
    GroundedNarrative,
    RenderedReportOutput,
    ReportingError,
    ReportingErrorCode,
    ReportSectionPresence,
    ReportSourceReference,
    ReportStatus,
    make_reporting_error,
)
from agentic_automl.reporting.settings import ReportingSettings
from agentic_automl.reporting.validator import EvidenceValidator, ReportConsistencyChecker

__all__ = [
    "ConsistencyCheckResult",
    "EvidenceBundle",
    "EvidenceIssue",
    "EvidenceIssueSeverity",
    "EvidenceValidator",
    "ExperimentReport",
    "ExternalHistorySource",
    "GroundedNarrative",
    "GroundedNarrativeGenerator",
    "RenderedReportOutput",
    "ReportBuilder",
    "ReportConsistencyChecker",
    "ReportController",
    "ReportSectionPresence",
    "ReportSourceReference",
    "ReportStatus",
    "ReportingError",
    "ReportingErrorCode",
    "ReportingSettings",
    "ResultCollector",
    "make_reporting_error",
    "render_report_html",
    "render_report_json",
]
