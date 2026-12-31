"""Section 04 Agentic Orchestration & Adaptive Planning (A1, A2, A3, A4).

- A1 (XIV-44, XIV-48–XIV-51): Hybrid capability registry, dependency-aware dispatch,
  authoritative run/candidate state machines, cooperative cancellation, deadlines,
  bounded retries, global run budgets, and replanning routing.
- A2 (XIV-45, XIV-52–XIV-55): Dataset-grounded experiment plan generation, typed
  versioned ExperimentPlan schema, deterministic compatibility validation, and
  bounded correction before A3 handoff.
- A3 (XIV-46, XIV-56–XIV-59): Option A adaptive plan-generation allowance, structural
  diversity/redundancy detection, lightweight prioritization, equal-then-adjust
  resource allocation, and single bounded top-up recommendation.
- A4 (XIV-47, XIV-60–XIV-63): Outcome intake, failure classification, repeated-failure
  detection, RETAIN/REFINE/REPLACE/STOP policy, and A1-authorized two-path routing.
"""

from agentic_automl.agents.adaptive_selector import (
    AdaptiveCandidatePolicy,
    AdaptiveCandidateSelector,
    CandidatePrioritizerAndAllocator,
    PlanDiversityAnalyzer,
)
from agentic_automl.agents.control import (
    CancellationCoordinator,
    CancellationOwner,
    DeadlineManager,
    RetryPolicyCoordinator,
    RunBudgetManager,
    resolve_terminal_run_state,
)
from agentic_automl.agents.errors import (
    AgentError,
    AgentErrorCode,
    make_agent_error,
)
from agentic_automl.agents.orchestration_schemas import (
    TERMINAL_CANDIDATE_STATES,
    TERMINAL_RUN_STATES,
    BudgetConsumption,
    CancellationPhase,
    CancellationRecord,
    CandidateRecord,
    CandidateState,
    CapabilityKind,
    DispatchAuthorization,
    RunBudgetPolicy,
    RunState,
    ServiceCapabilityEntry,
    StateTransitionRecord,
    TrustClass,
    WorkflowRunRecord,
)
from agentic_automl.agents.orchestrator import (
    AutoMLOrchestrator,
    RevisionExecutionOutcome,
)
from agentic_automl.agents.plan_schemas import (
    EXPERIMENT_PLAN_SCHEMA_VERSION,
    SUPPORTED_PLAN_SCHEMA_VERSIONS,
    ExperienceAdvisoryRef,
    ExperimentPlan,
    PlanConstraints,
    PlanEvaluationStrategy,
    PlanFeatureStrategy,
    PlanGenerationHandoff,
    PlanGenerationRequest,
    PlanModelStrategy,
    PlanPreprocessingStrategy,
    PlanProvenance,
    PlanTuningIntent,
    PlanValidationIssue,
    PlanValidationReport,
    RejectedPlanRecord,
    TuningIntensity,
    parse_experiment_plan_json,
)
from agentic_automl.agents.plan_validation import PlanValidator
from agentic_automl.agents.planner import (
    ExperimentPlanner,
    PlanningContext,
)
from agentic_automl.agents.registry import (
    AgentServiceRegistry,
    DependencyAwareDispatcher,
    build_default_service_registry,
    check_fallback_compatibility,
)
from agentic_automl.agents.revision import (
    OutcomeDiagnoser,
    RevisionDecisionPolicy,
    RevisionProposalGenerator,
)
from agentic_automl.agents.revision_schemas import (
    OUTCOME_CONTRACT_VERSION,
    SUPPORTED_OUTCOME_VERSIONS,
    ExperimentOutcomeInput,
    FailureClass,
    FailureSignature,
    OutcomeDiagnosis,
    PriorAttemptRecord,
    ProposedPlanChange,
    ReplacementGuidance,
    RevisionDecisionType,
    RevisionProposal,
    RevisionRoutingPath,
)
from agentic_automl.agents.selection_schemas import (
    AllocationStrategyKind,
    AllowanceProposal,
    CandidateAllocation,
    CandidatePriorityScore,
    CandidateSelectionResult,
    DiversityAssessment,
    ObservedCandidateEvidence,
    PairwiseSimilarity,
    PlanFeatureVector,
    RejectedCandidateDecision,
    StoppingDecision,
    TopUpRecommendation,
)
from agentic_automl.agents.settings import AgentSettings
from agentic_automl.agents.state_service import (
    CANDIDATE_TRANSITIONS,
    RUN_TRANSITIONS,
    WorkflowStateService,
)

__all__ = [
    "CANDIDATE_TRANSITIONS",
    "EXPERIMENT_PLAN_SCHEMA_VERSION",
    "OUTCOME_CONTRACT_VERSION",
    "RUN_TRANSITIONS",
    "SUPPORTED_OUTCOME_VERSIONS",
    "SUPPORTED_PLAN_SCHEMA_VERSIONS",
    "TERMINAL_CANDIDATE_STATES",
    "TERMINAL_RUN_STATES",
    "AdaptiveCandidatePolicy",
    "AdaptiveCandidateSelector",
    "AgentError",
    "AgentErrorCode",
    "AgentServiceRegistry",
    "AgentSettings",
    "AllocationStrategyKind",
    "AllowanceProposal",
    "AutoMLOrchestrator",
    "BudgetConsumption",
    "CancellationCoordinator",
    "CancellationOwner",
    "CancellationPhase",
    "CancellationRecord",
    "CandidateAllocation",
    "CandidatePriorityScore",
    "CandidatePrioritizerAndAllocator",
    "CandidateRecord",
    "CandidateSelectionResult",
    "CandidateState",
    "CapabilityKind",
    "DeadlineManager",
    "DependencyAwareDispatcher",
    "DispatchAuthorization",
    "DiversityAssessment",
    "ExperienceAdvisoryRef",
    "ExperimentOutcomeInput",
    "ExperimentPlan",
    "ExperimentPlanner",
    "FailureClass",
    "FailureSignature",
    "ObservedCandidateEvidence",
    "OutcomeDiagnoser",
    "OutcomeDiagnosis",
    "PairwiseSimilarity",
    "PlanConstraints",
    "PlanDiversityAnalyzer",
    "PlanEvaluationStrategy",
    "PlanFeatureStrategy",
    "PlanFeatureVector",
    "PlanGenerationHandoff",
    "PlanGenerationRequest",
    "PlanModelStrategy",
    "PlanPreprocessingStrategy",
    "PlanProvenance",
    "PlanTuningIntent",
    "PlanValidationIssue",
    "PlanValidationReport",
    "PlanValidator",
    "PlanningContext",
    "PriorAttemptRecord",
    "ProposedPlanChange",
    "RejectedCandidateDecision",
    "RejectedPlanRecord",
    "ReplacementGuidance",
    "RetryPolicyCoordinator",
    "RevisionDecisionPolicy",
    "RevisionDecisionType",
    "RevisionExecutionOutcome",
    "RevisionProposal",
    "RevisionProposalGenerator",
    "RevisionRoutingPath",
    "RunBudgetManager",
    "RunBudgetPolicy",
    "RunState",
    "ServiceCapabilityEntry",
    "StateTransitionRecord",
    "StoppingDecision",
    "TopUpRecommendation",
    "TrustClass",
    "TuningIntensity",
    "WorkflowRunRecord",
    "WorkflowStateService",
    "build_default_service_registry",
    "check_fallback_compatibility",
    "make_agent_error",
    "parse_experiment_plan_json",
    "resolve_terminal_run_state",
]
