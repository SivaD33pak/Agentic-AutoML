"""Section 07 Experiment Memory & Experience Repository (E1, E2, E3).

- E1 (XIV-114, XIV-117–XIV-120): Authoritative local SQLite experiment history,
  forward schema migrations, integrity checks, privacy-safe contextual metrics,
  recovery, and ST1.4 dataset-version unavailability acknowledgement.
- E2 (XIV-115, XIV-121–XIV-124): Structured task/dataset retrieval, bounded case
  ranking, evidence-qualified knowledge extraction, and D4-enforced privacy filtering.
- E3 (XIV-116, XIV-125–XIV-128): Bounded applicability assessment, A2/A3/A4 advisory
  guidance, influence traceability, and memory-off ablation controls.
"""

from agentic_automl.memory.errors import (
    MemoryError,
    MemoryErrorCode,
    make_memory_error,
)
from agentic_automl.memory.experience_planner import (
    ExperienceAwarePlanner,
    compute_a3_signal_deltas,
)
from agentic_automl.memory.migrations import (
    MIGRATIONS,
    Migration,
    apply_migrations,
    get_current_schema_version,
    run_integrity_check,
)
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
    VALID_A1_RUN_STATES,
    ArtifactAvailabilityState,
    EvaluationStage,
    ExperienceInfluenceRecord,
    ExperimentArtifactRecord,
    ExperimentConfigRecord,
    ExperimentEventRecord,
    ExperimentFailureRecord,
    ExperimentMetricRecord,
    ExperimentPlanRecord,
    ExperimentRunRecord,
    ExperimentTrialRecord,
    FailureCategory,
    InfluenceDecision,
    IntegrityCheckReport,
    MeasuredResourceRecord,
    MemoryAccessContext,
    MemoryPrivacyScope,
    MetricQualityFlag,
    PagedRunsResult,
    RunLineageBundle,
    SafeDatasetDescriptor,
)
from agentic_automl.memory.settings import MemorySettings

__all__ = [
    "MIGRATIONS",
    "VALID_A1_RUN_STATES",
    "A2GenerationHint",
    "A3PrioritizationSignal",
    "A4RevisionContextSignal",
    "ApplicabilityAssessment",
    "ArtifactAvailabilityState",
    "CaseFailureSummary",
    "CaseMetricSummary",
    "CompatibilityDimension",
    "EvaluationStage",
    "EvidenceStrength",
    "EvidenceType",
    "ExperienceAwarePlanner",
    "ExperienceInfluenceRecord",
    "ExperiencePlanningBundle",
    "ExperienceQuery",
    "ExperienceRetrievalResult",
    "ExperienceRetriever",
    "ExperimentArtifactRecord",
    "ExperimentConfigRecord",
    "ExperimentEventRecord",
    "ExperimentFailureRecord",
    "ExperimentMetricRecord",
    "ExperimentPlanRecord",
    "ExperimentRepository",
    "ExperimentRunRecord",
    "ExperimentTrialRecord",
    "ExtractedKnowledgeItem",
    "FailureCategory",
    "InfluenceDecision",
    "InfluenceLevel",
    "IntegrityCheckReport",
    "KnowledgeCategory",
    "MeasuredResourceRecord",
    "MemoryAccessContext",
    "MemoryError",
    "MemoryErrorCode",
    "MemoryPrivacyScope",
    "MemorySettings",
    "MetricQualityFlag",
    "Migration",
    "PagedRunsResult",
    "RetrievalStatus",
    "RetrievedCase",
    "RunLineageBundle",
    "SafeDatasetDescriptor",
    "apply_migrations",
    "compute_a3_signal_deltas",
    "get_current_schema_version",
    "make_memory_error",
    "run_integrity_check",
]
