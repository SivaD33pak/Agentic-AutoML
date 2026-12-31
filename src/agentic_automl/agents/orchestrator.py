"""A1 & A4.4 — AutoMLOrchestrator coordinating D1–D4, A2–A4, P1–P4, and M1–M5."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from agentic_automl.agents.adaptive_selector import AdaptiveCandidateSelector
from agentic_automl.agents.control import (
    CancellationCoordinator,
    DeadlineManager,
    RetryPolicyCoordinator,
    RunBudgetManager,
    resolve_terminal_run_state,
)
from agentic_automl.agents.errors import AgentError, AgentErrorCode, make_agent_error
from agentic_automl.agents.orchestration_schemas import (
    CandidateState,
    RunBudgetPolicy,
    RunState,
    WorkflowRunRecord,
)
from agentic_automl.agents.plan_schemas import (
    ExperienceAdvisoryRef,
    ExperimentPlan,
)
from agentic_automl.agents.planner import ExperimentPlanner, PlanningContext
from agentic_automl.agents.registry import (
    AgentServiceRegistry,
    DependencyAwareDispatcher,
    build_default_service_registry,
)
from agentic_automl.agents.revision import RevisionProposalGenerator
from agentic_automl.agents.revision_schemas import (
    ExperimentOutcomeInput,
    PriorAttemptRecord,
    RevisionDecisionType,
    RevisionProposal,
    RevisionRoutingPath,
)
from agentic_automl.agents.selection_schemas import CandidateAllocation, CandidateSelectionResult
from agentic_automl.agents.settings import AgentSettings
from agentic_automl.agents.state_service import WorkflowStateService
from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import (
    ConfigReference,
    ContextUpdateProposal,
    ErrorCategory,
    ErrorInfo,
    RunContext,
    RunId,
    utc_now,
)
from agentic_automl.data import (
    DatasetAccessLease,
    DatasetManager,
    DatasetProfile,
    NormalizedUserRequest,
    TaskUnderstandingAssessment,
)
from agentic_automl.evaluation import (
    ModelSelector,
    SelectionOutcomeStatus,
    SelectionPolicy,
    SelectionRecord,
)
from agentic_automl.hpo import (
    HPOBudget,
    HPOStudyConfig,
    HPOSummaryResult,
    OptimizationController,
    SamplerKind,
    SearchSpaceManager,
)
from agentic_automl.llm import LLMProvider
from agentic_automl.pipelines import PipelineSpecification, PipelineTaskType
from agentic_automl.privacy import PrivacyAssessment, PrivacyController
from agentic_automl.reporting import RenderedReportOutput, ReportController
from agentic_automl.sandbox import ResourceLimits, SandboxExecutionPolicy
from agentic_automl.training import (
    CandidateExecutionEnvelope,
    EvaluationScope,
    SplitConfig,
    TrainingController,
    TrainingJobRequest,
    TrainingJobStatus,
    TrainingResult,
    build_baseline_pipeline_spec,
)
from agentic_automl.training.metrics import get_metric_direction, resolve_primary_metric


@dataclass(frozen=True)
class RevisionExecutionOutcome:
    """Result of executing an A1-authorized A4 Path A or Path B revision."""

    proposal: RevisionProposal
    executed_plans: tuple[ExperimentPlan, ...]
    candidate_ids: tuple[str, ...]
    envelopes: tuple[CandidateExecutionEnvelope, ...]
    training_results: tuple[TrainingResult, ...]


class AutoMLOrchestrator:
    """Authoritative A1 control-plane orchestrating full bounded AutoML runs."""

    def __init__(
        self,
        *,
        workspace: ManagedWorkspace | None = None,
        settings: AgentSettings | None = None,
        service_registry: AgentServiceRegistry | None = None,
        state_service: WorkflowStateService | None = None,
        cancellation_coordinator: CancellationCoordinator | None = None,
        retry_coordinator: RetryPolicyCoordinator | None = None,
        llm_provider: LLMProvider | None = None,
        privacy_controller: PrivacyController | None = None,
        planner: ExperimentPlanner | None = None,
        selector: AdaptiveCandidateSelector | None = None,
        reviser: RevisionProposalGenerator | None = None,
        training_controller: TrainingController | None = None,
        optimization_controller: OptimizationController | None = None,
        model_selector: ModelSelector | None = None,
        report_controller: ReportController | None = None,
        experiment_repository: Any | None = None,
        experience_planner: Any | None = None,
        artifact_manager: Any | None = None,
    ) -> None:
        self._workspace = workspace
        self._settings = settings if settings is not None else AgentSettings()
        self._registry = (
            service_registry
            if service_registry is not None
            else build_default_service_registry()
        )
        self._state = (
            state_service
            if state_service is not None
            else WorkflowStateService(workspace=workspace)
        )
        self._cancel = (
            cancellation_coordinator
            if cancellation_coordinator is not None
            else CancellationCoordinator(self._settings)
        )
        self._retry = (
            retry_coordinator
            if retry_coordinator is not None
            else RetryPolicyCoordinator(self._settings)
        )
        self._planner = (
            planner
            if planner is not None
            else ExperimentPlanner(
                settings=self._settings,
                llm_provider=llm_provider,
                privacy_controller=privacy_controller,
            )
        )
        self._selector = (
            selector
            if selector is not None
            else AdaptiveCandidateSelector(settings=self._settings)
        )
        self._reviser = (
            reviser
            if reviser is not None
            else RevisionProposalGenerator(settings=self._settings)
        )
        self._training = training_controller
        self._hpo = optimization_controller
        self._model_selector = (
            model_selector if model_selector is not None else ModelSelector()
        )
        self._reporter = (
            report_controller if report_controller is not None else ReportController()
        )
        self._experiment_repository = experiment_repository
        self._experience_planner = experience_planner
        self._artifact_manager = artifact_manager

    @property
    def state_service(self) -> WorkflowStateService:
        return self._state

    @property
    def cancellation_coordinator(self) -> CancellationCoordinator:
        return self._cancel

    @property
    def service_registry(self) -> AgentServiceRegistry:
        return self._registry

    def request_cancellation(
        self,
        run_id: RunId,
        *,
        reason: str = "User requested cancellation",
    ) -> None:
        """Signal cooperative cancellation for an active run."""
        self._cancel.get_cancel_event(run_id).set()
        try:
            cur_state, ver = self._state.get_run_state(run_id)
            if cur_state not in {
                RunState.CANCELLING,
                RunState.COMPLETED,
                RunState.COMPLETED_WITH_WARNINGS,
                RunState.FAILED,
                RunState.CANCELLED,
                RunState.TIMED_OUT,
            }:
                self._state.transition_run(
                    run_id,
                    to_state=RunState.CANCELLING,
                    expected_version=ver,
                    idempotency_key=f"req_cancel:{run_id}",
                    reason=reason,
                )
        except AgentError:
            pass

    def _build_budget_policy(
        self,
        *,
        run_id: RunId,
        user_request: NormalizedUserRequest,
        override: RunBudgetPolicy | None = None,
    ) -> RunBudgetPolicy:
        if override is not None:
            return override
        prefs = user_request.resource_preferences
        timeout_s = (
            min(float(prefs.timeout_seconds), self._settings.a1_default_run_timeout_seconds)
            if prefs and prefs.timeout_seconds is not None
            else self._settings.a1_default_run_timeout_seconds
        )
        max_cands = (
            min(int(prefs.max_candidates), self._settings.a1_max_candidates)
            if prefs and prefs.max_candidates is not None
            else self._settings.a1_max_candidates
        )
        max_trials = (
            min(int(prefs.max_trials), self._settings.a1_max_total_experiments)
            if prefs and prefs.max_trials is not None
            else self._settings.a1_max_total_experiments
        )
        return RunBudgetPolicy(
            budget_id=f"budget_{run_id}",
            run_timeout_seconds=timeout_s,
            task_timeout_seconds=min(self._settings.a1_default_task_timeout_seconds, timeout_s),
            max_candidates=max_cands,
            max_total_experiments=max_trials,
            max_llm_calls=self._settings.a1_max_llm_calls,
            max_llm_tokens=self._settings.a1_max_llm_tokens,
            max_revisions=self._settings.a1_max_revisions,
            max_transient_retries=self._settings.a1_max_transient_retries,
        )

    def _execute_candidate_plan(
        self,
        *,
        run_id: RunId,
        correlation_id: str,
        candidate_id: str,
        plan: ExperimentPlan,
        allocation: CandidateAllocation,
        dataset_profile: DatasetProfile,
        task_assessment: TaskUnderstandingAssessment,
        dataset_relative_path: str,
        split_config: SplitConfig,
        enable_hpo: bool,
        random_seed: int,
        deadline: DeadlineManager,
        budget_mgr: RunBudgetManager,
        cancel_event: threading.Event,
    ) -> tuple[CandidateExecutionEnvelope | None, HPOSummaryResult | None, PipelineSpecification]:
        assert self._training is not None
        spec = plan.to_pipeline_specification(
            candidate_id=candidate_id,
            run_id=run_id,
            task_id=plan.task_id,
            random_state=random_seed,
        )
        exp_id = f"exp_{uuid.uuid4().hex[:10]}"
        eff_alloc_timeout = min(allocation.timeout_seconds, budget_mgr.policy.task_timeout_seconds)
        task_dl = deadline.task_deadline(eff_alloc_timeout)
        svc_timeout = deadline.service_timeout_seconds(
            task_deadline_at=task_dl,
            requested_service_seconds=eff_alloc_timeout,
        )
        policy = SandboxExecutionPolicy(
            image="agentic-automl-sandbox:latest",
            worker_mode="m1_train",
            limits=ResourceLimits(timeout_seconds=svc_timeout),
        )

        if (
            enable_hpo
            and self._hpo is not None
            and plan.tuning.enabled
            and allocation.max_trials > 1
        ):
            hpo_cfg = HPOStudyConfig(
                study_name=f"study_{run_id}_{candidate_id}",
                run_id=run_id,
                experiment_id=exp_id,
                correlation_id=correlation_id,
                base_spec=spec,
                dataset_reference=dataset_profile.dataset_reference,
                primary_metric=plan.evaluation.primary_metric,
                direction=plan.evaluation.direction,
                split_config=split_config,
                sampler=(
                    SamplerKind.RANDOM
                    if plan.tuning.sampler == "random"
                    else SamplerKind.TPE
                ),
                budget=HPOBudget(
                    max_trials=allocation.max_trials,
                    total_timeout_seconds=svc_timeout,
                    per_trial_timeout_seconds=min(svc_timeout, 60.0),
                ),
                random_seed=random_seed,
            )
            summary = self._hpo.optimize(
                hpo_cfg,
                dataset_profile=dataset_profile,
                task_assessment=task_assessment,
                dataset_relative_path=dataset_relative_path,
                base_policy=policy,
                cancel_event=cancel_event,
            )
            budget_mgr.record_experiment_execution(trials_count=max(1, summary.total_trials_run))
            best_spec = summary.best_pipeline_spec or spec
            return None, summary, best_spec

        job = TrainingJobRequest(
            run_id=run_id,
            experiment_id=exp_id,
            candidate_id=candidate_id,
            correlation_id=correlation_id,
            spec=spec,
            dataset_reference=dataset_profile.dataset_reference,
            target_column=spec.target_column,
            task_type=spec.task_type,
            primary_metric=plan.evaluation.primary_metric,
            evaluation_scope=EvaluationScope.DEVELOPMENT_VALIDATION,
            split_config=split_config,
            random_seed=random_seed,
        )

        def _run_once(
            logical_task_id: str, attempt: int
        ) -> tuple[CandidateExecutionEnvelope, ErrorInfo | None]:
            env = self._training.execute_job(
                job,
                dataset_profile=dataset_profile,
                task_assessment=task_assessment,
                dataset_relative_path=dataset_relative_path,
                policy=policy,
                cancel_event=cancel_event,
            )
            tr = env.training_result
            if tr is not None and tr.status in {
                TrainingJobStatus.SUCCEEDED,
                TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE,
            }:
                return env, None
            return env, (tr.error if tr is not None else env.sandbox_result.error)

        envelope, _, _ = self._retry.execute_with_transient_retry(
            task_id=f"task_train_{candidate_id}",
            fn=_run_once,
            max_retries=budget_mgr.policy.max_transient_retries,
        )
        budget_mgr.record_experiment_execution(trials_count=1)
        return envelope, None, spec

    def route_a4_revision(
        self,
        *,
        run_id: RunId,
        correlation_id: str,
        outcome: ExperimentOutcomeInput,
        current_plan: ExperimentPlan,
        planning_context: PlanningContext,
        dataset_relative_path: str,
        budget_mgr: RunBudgetManager,
        deadline: DeadlineManager,
        split_config: SplitConfig,
        prior_attempts: Sequence[PriorAttemptRecord] = (),
        random_seed: int = 42,
        cancel_event: threading.Event | None = None,
    ) -> RevisionExecutionOutcome:
        """A4.4 A1-authorized two-path routing (Path A targeted vs Path B new strategy)."""
        if self._training is None:
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.RUN_FAILED,
                    "TrainingController is required for executing revised candidates",
                    category=ErrorCategory.CONFIGURATION,
                    run_id=run_id,
                    correlation_id=correlation_id,
                )
            )

        rev_num = budget_mgr.authorize_a4_revision(run_id=run_id, correlation_id=correlation_id)
        proposal = self._reviser.propose_revision(
            outcome=outcome,
            current_plan=current_plan,
            dataset_profile=planning_context.dataset_profile,
            task_assessment=planning_context.task_assessment,
            privacy_assessment=planning_context.privacy_assessment,
            prior_attempts=prior_attempts,
            revision_number=rev_num,
            max_revisions_allowed=budget_mgr.policy.max_revisions,
            remaining_budget_seconds=max(0.0, deadline.remaining_run_seconds()),
            remaining_experiments=budget_mgr.remaining_experiments(),
        )

        if proposal.decision in {RevisionDecisionType.RETAIN, RevisionDecisionType.STOP}:
            return RevisionExecutionOutcome(
                proposal=proposal,
                executed_plans=(),
                candidate_ids=(),
                envelopes=(),
                training_results=(),
            )

        plans_to_run: list[ExperimentPlan] = []
        allocations: list[CandidateAllocation] = []

        if (
            proposal.routing_path == RevisionRoutingPath.PATH_A_TARGETED_ADJUSTMENT
            and proposal.revised_plan is not None
        ):
            # Path A: A4 -> A1 -> Pipeline Generation -> P4 -> M1
            cand_id = f"{outcome.candidate_id}_pa{rev_num}"
            plans_to_run.append(proposal.revised_plan)
            allocations.append(
                CandidateAllocation(
                    candidate_id=cand_id,
                    plan_id=proposal.revised_plan.plan_id,
                    priority_rank=1,
                    timeout_seconds=min(
                        budget_mgr.policy.task_timeout_seconds,
                        max(1.0, deadline.remaining_run_seconds()),
                    ),
                    max_trials=1,
                    allocation_phase="adjusted",
                    rationale="A1-authorized Path A targeted adjustment.",
                )
            )
        elif (
            proposal.routing_path == RevisionRoutingPath.PATH_B_NEW_STRATEGY
            and proposal.replacement_guidance is not None
        ):
            # Path B: A4 -> A1 -> A2 -> A3 -> Pipeline Generation -> P4 -> M1
            prop = self._selector.count_policy.propose_generation_allowance(
                dataset_profile=planning_context.dataset_profile,
                task_assessment=planning_context.task_assessment,
                a1_max_candidates=max(1, min(2, budget_mgr.remaining_candidates())),
                remaining_run_seconds=max(0.0, deadline.remaining_run_seconds()),
                remaining_llm_calls=max(1, budget_mgr.remaining_llm_calls()),
            )
            if prop.can_proceed and budget_mgr.remaining_candidates() > 0:
                gen_req = budget_mgr.authorize_a2_allowance(
                    proposal=prop,
                    run_id=run_id,
                    request_id=f"{planning_context.user_request.request_id}_pb{rev_num}",
                    correlation_id=correlation_id,
                    deadline=deadline,
                    existing_model_families=proposal.replacement_guidance.avoid_model_families,
                ).model_copy(update={"constraints": proposal.replacement_guidance.constraints})
                handoff = self._planner.generate_plans(planning_context, gen_req)
                budget_mgr.record_llm_usage(
                    calls=handoff.llm_calls_used, tokens=handoff.tokens_used
                )
                sel = self._selector.select_candidates(
                    run_id=run_id,
                    correlation_id=correlation_id,
                    handoff=handoff,
                    dataset_profile=planning_context.dataset_profile,
                    task_assessment=planning_context.task_assessment,
                    a1_max_candidates=min(2, budget_mgr.remaining_candidates()),
                    remaining_run_seconds=max(0.0, deadline.remaining_run_seconds()),
                    remaining_trials=max(1, budget_mgr.remaining_experiments()),
                    candidate_id_prefix=f"cand_pb{rev_num}",
                )
                if sel.allocations:
                    budget_mgr.validate_a3_allocations(sel.allocations, deadline=deadline)
                    plans_to_run.extend(sel.selected_plans)
                    allocations.extend(sel.allocations)

        envelopes: list[CandidateExecutionEnvelope] = []
        results: list[TrainingResult] = []
        c_ids: list[str] = []
        ev = cancel_event if cancel_event is not None else self._cancel.get_cancel_event(run_id)

        for plan, alloc in zip(plans_to_run, allocations, strict=True):
            if ev.is_set() or deadline.is_run_expired():
                break
            c_ids.append(alloc.candidate_id)
            env, _, _ = self._execute_candidate_plan(
                run_id=run_id,
                correlation_id=correlation_id,
                candidate_id=alloc.candidate_id,
                plan=plan,
                allocation=alloc,
                dataset_profile=planning_context.dataset_profile,
                task_assessment=planning_context.task_assessment,
                dataset_relative_path=dataset_relative_path,
                split_config=split_config,
                enable_hpo=False,
                random_seed=random_seed,
                deadline=deadline,
                budget_mgr=budget_mgr,
                cancel_event=ev,
            )
            if env is not None:
                envelopes.append(env)
                if env.training_result is not None:
                    results.append(env.training_result)

        return RevisionExecutionOutcome(
            proposal=proposal,
            executed_plans=tuple(plans_to_run),
            candidate_ids=tuple(c_ids),
            envelopes=tuple(envelopes),
            training_results=tuple(results),
        )

    def run_workflow(
        self,
        *,
        run_id: RunId,
        correlation_id: str,
        user_request: NormalizedUserRequest,
        dataset_profile: DatasetProfile,
        task_assessment: TaskUnderstandingAssessment,
        privacy_assessment: PrivacyAssessment,
        dataset_relative_path: str,
        dataset_manager: DatasetManager | None = None,
        experience_refs: Sequence[ExperienceAdvisoryRef] = (),
        budget_policy: RunBudgetPolicy | None = None,
        split_config: SplitConfig | None = None,
        enable_hpo: bool = False,
        include_baseline: bool = True,
        run_final_test: bool = False,
        generate_report: bool = True,
        random_seed: int = 42,
        access_context: Any | None = None,
        disable_memory_influence: bool = False,
        package_final_artifact: bool = False,
        artifact_manager: Any | None = None,
    ) -> WorkflowRunRecord:
        """Execute a complete A1-governed AutoML workflow within bounded budgets & safety."""
        if self._training is None:
            raise AgentError(
                make_agent_error(
                    AgentErrorCode.RUN_FAILED,
                    "AutoMLOrchestrator requires a TrainingController to execute runs",
                    category=ErrorCategory.CONFIGURATION,
                    run_id=run_id,
                    correlation_id=correlation_id,
                )
            )

        policy = self._build_budget_policy(
            run_id=run_id, user_request=user_request, override=budget_policy
        )
        budget_mgr = RunBudgetManager(policy)
        deadline = DeadlineManager(run_timeout_seconds=policy.run_timeout_seconds)
        cancel_ev = self._cancel.get_cancel_event(run_id)
        dispatcher = DependencyAwareDispatcher(
            self._registry, max_concurrent_tasks=self._settings.a1_max_concurrent_tasks
        )
        eff_split = split_config if split_config is not None else SplitConfig()

        initial_ctx = RunContext(
            run_id=run_id,
            correlation_id=correlation_id,
            request_id=user_request.request_id,
            objective_reference=user_request.objective_original[:512],
            task_type=task_assessment.task_interpretation.task_type.value,
            dataset_reference=dataset_profile.dataset_reference,
            config_reference=ConfigReference(
                config_version="1.0",
                environment="local",
            ),
            random_seed=random_seed,
            privacy_decision=privacy_assessment.to_f3_decision_reference(),
            workflow_stage=RunState.INITIALIZED.value,
        )
        self._state.create_run(
            run_id=run_id,
            correlation_id=correlation_id,
            request_id=user_request.request_id,
            initial_context=initial_ctx,
        )

        lease: DatasetAccessLease | None = None
        if dataset_manager is not None:
            lease = dataset_manager.acquire_lease(
                dataset_profile.dataset_reference.dataset_id,
                dataset_profile.dataset_reference.dataset_version,
                run_id=run_id,
                holder="A1",
            )

        warnings: list[str] = []
        fatal_error: ErrorInfo | None = None
        all_specs: list[PipelineSpecification] = []
        all_generated_plans: dict[str, ExperimentPlan] = {}
        all_sandbox_results = []
        all_training_results: list[TrainingResult] = []
        all_hpo_summaries: list[HPOSummaryResult] = []
        plan_by_candidate: dict[str, ExperimentPlan] = {}
        selection_record: SelectionRecord | None = None
        rendered_report: RenderedReportOutput | None = None
        timed_out = False
        diagnostics: dict[str, Any] = {}
        experience_bundle: Any | None = None
        verified_artifact_refs: list[Any] = []

        try:
            _, ver = self._state.get_run_state(run_id)
            _, ver, _ = self._state.transition_run(
                run_id,
                to_state=RunState.PLANNING,
                expected_version=ver,
                idempotency_key=f"step_plan:{run_id}",
                reason="D1–D4 inputs verified; entering A3 Option A -> A2 planning",
            )

            effective_exp_refs = list(experience_refs)
            exp_planner = self._experience_planner
            if exp_planner is None and self._experiment_repository is not None:
                from agentic_automl.memory.experience_planner import ExperienceAwarePlanner

                exp_planner = ExperienceAwarePlanner(repository=self._experiment_repository)

            if exp_planner is not None:
                experience_bundle = exp_planner.build_planning_bundle(
                    run_id=run_id,
                    task_type=task_assessment.task_interpretation.task_type.value,
                    dataset_profile=dataset_profile,
                    access_context=access_context,
                    primary_metric=user_request.metric_preference,
                    max_budget_seconds=policy.run_timeout_seconds,
                    disable_memory_influence=disable_memory_influence,
                )
                diagnostics["memory_mode"] = experience_bundle.memory_mode
                diagnostics["ablation_disabled"] = experience_bundle.ablation_disabled
                for ref in experience_bundle.a2_advisory_refs:
                    effective_exp_refs.append(ref)

            planning_ctx = PlanningContext(
                user_request=user_request,
                dataset_profile=dataset_profile,
                task_assessment=task_assessment,
                privacy_assessment=privacy_assessment,
                experience_refs=tuple(effective_exp_refs),
            )

            # Option A Step 1: A3 proposes generation allowance -> A1 authorizes -> A2 generates.
            allowance_prop = self._selector.count_policy.propose_generation_allowance(
                dataset_profile=dataset_profile,
                task_assessment=task_assessment,
                a1_max_candidates=budget_mgr.remaining_candidates(),
                remaining_run_seconds=deadline.remaining_run_seconds(),
                remaining_llm_calls=budget_mgr.remaining_llm_calls(),
                experience_hint_count=len(effective_exp_refs),
            )
            plan_req = budget_mgr.authorize_a2_allowance(
                proposal=allowance_prop,
                run_id=run_id,
                request_id=user_request.request_id,
                correlation_id=correlation_id,
                deadline=deadline,
            )
            _, handoff = dispatcher.dispatch(
                run_id=run_id,
                correlation_id=correlation_id,
                task_id="task_a2_plan",
                service_id="a2_planner",
                fn=lambda: self._planner.generate_plans(planning_ctx, plan_req),
            )
            for p in handoff.valid_plans:
                all_generated_plans[p.plan_id] = p
            budget_mgr.record_llm_usage(
                calls=handoff.llm_calls_used, tokens=handoff.tokens_used
            )

            _, ver, _ = self._state.transition_run(
                run_id,
                to_state=RunState.SELECTING_CANDIDATES,
                expected_version=ver,
                idempotency_key=f"step_select:{run_id}",
                reason="A2 generated validated plans; running A3 diversity & selection",
            )

            exp_signal_deltas: dict[str, float] | None = None
            if experience_bundle is not None and experience_bundle.a3_signals:
                from agentic_automl.memory.experience_planner import compute_a3_signal_deltas

                exp_signal_deltas = compute_a3_signal_deltas(
                    handoff.valid_plans,
                    experience_bundle.a3_signals,
                )

            sel_res: CandidateSelectionResult = self._selector.select_candidates(
                run_id=run_id,
                correlation_id=correlation_id,
                handoff=handoff,
                dataset_profile=dataset_profile,
                task_assessment=task_assessment,
                a1_max_candidates=budget_mgr.remaining_candidates(),
                remaining_run_seconds=max(0.0, deadline.remaining_run_seconds()),
                remaining_trials=max(1, budget_mgr.remaining_experiments()),
                top_ups_used=budget_mgr.consumption.top_ups_used,
                experience_signal_deltas=exp_signal_deltas,
            )

            # Option A Step 2: At most one A1-authorized top-up if A3 recommends it.
            if (
                sel_res.top_up_recommendation.recommended
                and budget_mgr.consumption.top_ups_used < policy.max_top_ups
                and not cancel_ev.is_set()
                and not deadline.is_run_expired()
            ):
                top_req = budget_mgr.authorize_top_up(
                    sel_res.top_up_recommendation,
                    run_id=run_id,
                    request_id=f"{user_request.request_id}_topup",
                    correlation_id=correlation_id,
                    deadline=deadline,
                    existing_model_families=sel_res.diversity_assessment.unique_model_families,
                )
                top_handoff = self._planner.generate_plans(planning_ctx, top_req)
                for p in top_handoff.valid_plans:
                    all_generated_plans[p.plan_id] = p
                budget_mgr.record_llm_usage(
                    calls=top_handoff.llm_calls_used, tokens=top_handoff.tokens_used
                )
                combined_handoff = handoff.model_copy(
                    update={
                        "valid_plans": (*handoff.valid_plans, *top_handoff.valid_plans),
                        "rejected_plans": (*handoff.rejected_plans, *top_handoff.rejected_plans),
                    }
                )
                if experience_bundle is not None and experience_bundle.a3_signals:
                    from agentic_automl.memory.experience_planner import compute_a3_signal_deltas

                    exp_signal_deltas = compute_a3_signal_deltas(
                        combined_handoff.valid_plans,
                        experience_bundle.a3_signals,
                    )
                sel_res = self._selector.select_candidates(
                    run_id=run_id,
                    correlation_id=correlation_id,
                    handoff=combined_handoff,
                    dataset_profile=dataset_profile,
                    task_assessment=task_assessment,
                    a1_max_candidates=budget_mgr.remaining_candidates(),
                    remaining_run_seconds=max(0.0, deadline.remaining_run_seconds()),
                    remaining_trials=max(1, budget_mgr.remaining_experiments()),
                    top_ups_used=budget_mgr.consumption.top_ups_used,
                    experience_signal_deltas=exp_signal_deltas,
                )

            if sel_res.allocations:
                budget_mgr.validate_a3_allocations(sel_res.allocations, deadline=deadline)

            _, ver, _ = self._state.transition_run(
                run_id,
                to_state=RunState.EXECUTING_CANDIDATES,
                expected_version=ver,
                idempotency_key=f"step_exec:{run_id}",
                reason="A1 authorized A3 candidate allocations; executing candidates",
            )

            # Optional baseline execution (M1.2).
            task_type_p1 = (
                sel_res.selected_plans[0].task_type
                if sel_res.selected_plans
                else (
                    PipelineTaskType.REGRESSION
                    if task_assessment.task_interpretation.task_type.value == "regression"
                    else PipelineTaskType.BINARY_CLASSIFICATION
                )
            )
            primary_metric = resolve_primary_metric(
                user_request.metric_preference,
                task_type_p1,
                task_assessment=task_assessment,
            )
            if include_baseline and not cancel_ev.is_set() and not deadline.is_run_expired():
                base_spec = build_baseline_pipeline_spec(
                    dataset_profile,
                    task_assessment,
                    candidate_id="cand_baseline",
                    run_id=run_id,
                    random_state=random_seed,
                )
                all_specs.append(base_spec)
                base_job = TrainingJobRequest(
                    run_id=run_id,
                    experiment_id=f"exp_base_{uuid.uuid4().hex[:8]}",
                    candidate_id="cand_baseline",
                    correlation_id=correlation_id,
                    spec=base_spec,
                    dataset_reference=dataset_profile.dataset_reference,
                    target_column=base_spec.target_column,
                    task_type=base_spec.task_type,
                    primary_metric=primary_metric,
                    evaluation_scope=EvaluationScope.DEVELOPMENT_VALIDATION,
                    split_config=eff_split,
                    random_seed=random_seed,
                    is_baseline=True,
                )
                base_env = self._training.execute_job(
                    base_job,
                    dataset_profile=dataset_profile,
                    task_assessment=task_assessment,
                    dataset_relative_path=dataset_relative_path,
                    cancel_event=cancel_ev,
                )
                all_sandbox_results.append(base_env.sandbox_result)
                if base_env.training_result is not None:
                    all_training_results.append(base_env.training_result)

            # Register & execute selected candidates with per-candidate failure isolation.
            for plan, alloc in zip(sel_res.selected_plans, sel_res.allocations, strict=True):
                plan_by_candidate[alloc.candidate_id] = plan
                self._state.register_candidate(
                    run_id,
                    candidate_id=alloc.candidate_id,
                    plan_id=plan.plan_id,
                    estimator_id=plan.model.estimator.component_id,
                )

            failed_envelopes: list[tuple[CandidateExecutionEnvelope, ExperimentPlan]] = []
            for plan, alloc in zip(sel_res.selected_plans, sel_res.allocations, strict=True):
                if cancel_ev.is_set():
                    break
                if deadline.is_run_expired():
                    timed_out = True
                    break

                cand_rec = next(
                    c
                    for c in self._state.get_candidates(run_id)
                    if c.candidate_id == alloc.candidate_id
                )
                cand_rec = self._state.transition_candidate(
                    run_id,
                    candidate_id=alloc.candidate_id,
                    to_state=CandidateState.RUNNING,
                    expected_version=cand_rec.version,
                    idempotency_key=f"cand_run:{run_id}:{alloc.candidate_id}",
                    reason="A1 dispatched candidate to P4/M1 sandbox",
                )
                env, hpo_sum, spec = self._execute_candidate_plan(
                    run_id=run_id,
                    correlation_id=correlation_id,
                    candidate_id=alloc.candidate_id,
                    plan=plan,
                    allocation=alloc,
                    dataset_profile=dataset_profile,
                    task_assessment=task_assessment,
                    dataset_relative_path=dataset_relative_path,
                    split_config=eff_split,
                    enable_hpo=enable_hpo,
                    random_seed=random_seed,
                    deadline=deadline,
                    budget_mgr=budget_mgr,
                    cancel_event=cancel_ev,
                )
                all_specs.append(spec)

                if hpo_sum is not None:
                    all_hpo_summaries.append(hpo_sum)
                    seen_cids = {s.candidate_id for s in all_specs}
                    base_for_trials = plan.to_pipeline_specification(
                        candidate_id=alloc.candidate_id,
                        run_id=run_id,
                        task_id=plan.task_id,
                        random_state=random_seed,
                    )
                    search_mgr = SearchSpaceManager()
                    for trial_rec in hpo_sum.trials:
                        if trial_rec.trial_candidate_id not in seen_cids:
                            all_specs.append(
                                search_mgr.apply_trial_params(
                                    base_for_trials,
                                    trial_rec.params,
                                    trial_candidate_id=trial_rec.trial_candidate_id,
                                )
                            )
                            seen_cids.add(trial_rec.trial_candidate_id)
                    if hpo_sum.best_training_result is not None:
                        self._state.transition_candidate(
                            run_id,
                            candidate_id=alloc.candidate_id,
                            to_state=CandidateState.SUCCEEDED,
                            expected_version=cand_rec.version,
                            idempotency_key=f"cand_done:{run_id}:{alloc.candidate_id}",
                            reason="Candidate completed HPO successfully",
                            experiment_id=hpo_sum.experiment_id,
                            primary_score=hpo_sum.best_objective_value,
                        )
                    else:
                        self._state.transition_candidate(
                            run_id,
                            candidate_id=alloc.candidate_id,
                            to_state=CandidateState.RUNTIME_FAILED,
                            expected_version=cand_rec.version,
                            idempotency_key=f"cand_fail:{run_id}:{alloc.candidate_id}",
                            reason="Candidate HPO produced zero valid trials",
                            experiment_id=hpo_sum.experiment_id,
                        )
                elif env is not None:
                    all_sandbox_results.append(env.sandbox_result)
                    tr = env.training_result
                    if tr is not None:
                        all_training_results.append(tr)
                        if tr.status in {
                            TrainingJobStatus.SUCCEEDED,
                            TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE,
                        }:
                            score = (
                                tr.validation_metrics.primary_score
                                if tr.validation_metrics is not None
                                else None
                            )
                            self._state.transition_candidate(
                                run_id,
                                candidate_id=alloc.candidate_id,
                                to_state=CandidateState.SUCCEEDED,
                                expected_version=cand_rec.version,
                                idempotency_key=f"cand_done:{run_id}:{alloc.candidate_id}",
                                reason="Candidate training succeeded",
                                experiment_id=tr.experiment_id,
                                primary_score=score,
                            )
                        else:
                            failed_envelopes.append((env, plan))
                            fail_state = (
                                CandidateState.TIMED_OUT
                                if tr.status == TrainingJobStatus.TIMEOUT
                                else (
                                    CandidateState.RESOURCE_EXHAUSTED
                                    if tr.status == TrainingJobStatus.RESOURCE_EXHAUSTED
                                    else (
                                        CandidateState.VALIDATION_FAILED
                                        if tr.status == TrainingJobStatus.INVALID_CONFIG
                                        else CandidateState.RUNTIME_FAILED
                                    )
                                )
                            )
                            self._state.transition_candidate(
                                run_id,
                                candidate_id=alloc.candidate_id,
                                to_state=fail_state,
                                expected_version=cand_rec.version,
                                idempotency_key=f"cand_fail:{run_id}:{alloc.candidate_id}",
                                reason=tr.error.message if tr.error else "Candidate failed",
                                experiment_id=tr.experiment_id,
                                error=tr.error,
                            )

            # A1.4: If ALL non-baseline candidates failed, trigger bounded A4 replanning.
            succeeded_cands = self._state.get_succeeded_candidates(run_id)
            if (
                not succeeded_cands
                and failed_envelopes
                and not cancel_ev.is_set()
                and not deadline.is_run_expired()
                and budget_mgr.remaining_revisions() > 0
            ):
                _, ver, _ = self._state.transition_run(
                    run_id,
                    to_state=RunState.REPLANNING,
                    expected_version=ver,
                    idempotency_key=f"step_replan:{run_id}",
                    reason="All selected candidates failed; routing to bounded A4 replanning",
                )
                first_env, first_plan = failed_envelopes[0]
                outcome_in = ExperimentOutcomeInput.from_training_envelope(
                    first_env, plan_id=first_plan.plan_id
                )
                rev_out = self.route_a4_revision(
                    run_id=run_id,
                    correlation_id=correlation_id,
                    outcome=outcome_in,
                    current_plan=first_plan,
                    planning_context=planning_ctx,
                    dataset_relative_path=dataset_relative_path,
                    budget_mgr=budget_mgr,
                    deadline=deadline,
                    split_config=eff_split,
                    random_seed=random_seed,
                    cancel_event=cancel_ev,
                )
                for rev_plan, rev_cid in zip(
                    rev_out.executed_plans, rev_out.candidate_ids, strict=True
                ):
                    plan_by_candidate[rev_cid] = rev_plan
                    self._state.register_candidate(
                        run_id,
                        candidate_id=rev_cid,
                        plan_id=rev_plan.plan_id,
                        estimator_id=rev_plan.model.estimator.component_id,
                    )
                for env in rev_out.envelopes:
                    all_sandbox_results.append(env.sandbox_result)
                for tr in rev_out.training_results:
                    all_training_results.append(tr)
                    c_rec = next(
                        c
                        for c in self._state.get_candidates(run_id)
                        if c.candidate_id == tr.candidate_id
                    )
                    c_rec = self._state.transition_candidate(
                        run_id,
                        candidate_id=tr.candidate_id,
                        to_state=CandidateState.RUNNING,
                        expected_version=c_rec.version,
                        idempotency_key=f"rev_run:{run_id}:{tr.candidate_id}",
                        reason="A4 revision executed via A1",
                    )
                    if tr.status in {
                        TrainingJobStatus.SUCCEEDED,
                        TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE,
                    }:
                        self._state.transition_candidate(
                            run_id,
                            candidate_id=tr.candidate_id,
                            to_state=CandidateState.SUCCEEDED,
                            expected_version=c_rec.version,
                            idempotency_key=f"rev_ok:{run_id}:{tr.candidate_id}",
                            reason="A4 revision succeeded",
                            experiment_id=tr.experiment_id,
                            primary_score=(
                                tr.validation_metrics.primary_score
                                if tr.validation_metrics
                                else None
                            ),
                        )
                    else:
                        self._state.transition_candidate(
                            run_id,
                            candidate_id=tr.candidate_id,
                            to_state=CandidateState.RUNTIME_FAILED,
                            expected_version=c_rec.version,
                            idempotency_key=f"rev_fail:{run_id}:{tr.candidate_id}",
                            reason=tr.error.message if tr.error else "Revision failed",
                            experiment_id=tr.experiment_id,
                            error=tr.error,
                        )

            # Handle cooperative cancellation if triggered during execution.
            if cancel_ev.is_set():
                self._cancel.request_and_coordinate(
                    run_id=run_id,
                    state_service=self._state,
                    reason="Cooperative cancellation during workflow",
                )
            elif not self._state.is_terminal(run_id):
                _, ver, _ = self._state.transition_run(
                    run_id,
                    to_state=RunState.EVALUATING,
                    expected_version=ver,
                    idempotency_key=f"step_eval:{run_id}",
                    reason="Entering M3 candidate comparison and selection",
                )
                sel_policy = SelectionPolicy(
                    primary_metric=primary_metric,
                    direction=get_metric_direction(primary_metric),
                )
                selection_record = self._model_selector.compare_and_select(
                    run_id=run_id,
                    correlation_id=correlation_id,
                    dataset_reference=dataset_profile.dataset_reference,
                    task_type=task_type_p1,
                    policy=sel_policy,
                    training_results=all_training_results,
                    hpo_summaries=all_hpo_summaries,
                )
                if (
                    run_final_test
                    and selection_record.outcome_status
                    in {
                        SelectionOutcomeStatus.SELECTED,
                        SelectionOutcomeStatus.SELECTED_WITH_TIE_BREAKER,
                    }
                    and selection_record.selected_candidate_id is not None
                ):
                    winner_spec = next(
                        (
                            s
                            for s in all_specs
                            if s.candidate_id == selection_record.selected_candidate_id
                        ),
                        None,
                    )
                    if winner_spec is not None:
                        selection_record = self._model_selector.authorize_and_run_final_test(
                            selection_record,
                            selected_spec=winner_spec,
                            training_controller=self._training,
                            dataset_profile=dataset_profile,
                            task_assessment=task_assessment,
                            dataset_relative_path=dataset_relative_path,
                            split_config=eff_split,
                            random_seed=random_seed,
                        )

                if generate_report and self._state.get_succeeded_candidates(run_id):
                    _, ver, _ = self._state.transition_run(
                        run_id,
                        to_state=RunState.REPORTING,
                        expected_version=ver,
                        idempotency_key=f"step_report:{run_id}",
                        reason="Generating M5 provenance-verified HTML & JSON report",
                    )
                    latest_ctx = self._state.get_latest_snapshot(run_id).context
                    rendered_report = self._reporter.generate_report(
                        run_id=run_id,
                        correlation_id=correlation_id,
                        run_context=latest_ctx,
                        workflow_status="completed",
                        dataset_profile=dataset_profile,
                        task_assessment=task_assessment,
                        privacy_decision=privacy_assessment.to_f3_decision_reference(),
                        pipeline_specs=all_specs,
                        sandbox_results=all_sandbox_results,
                        training_results=all_training_results,
                        hpo_summaries=all_hpo_summaries,
                        selection_record=selection_record,
                        final_test_result=(
                            selection_record.final_test_result
                            if selection_record is not None
                            else None
                        ),
                        workspace=self._workspace,
                    )

                eff_artifact_mgr = (
                    artifact_manager if artifact_manager is not None else self._artifact_manager
                )
                if (
                    package_final_artifact
                    and eff_artifact_mgr is not None
                    and self._workspace is not None
                    and selection_record is not None
                    and selection_record.selection_locked
                    and selection_record.selected_candidate_id is not None
                    and selection_record.selected_experiment_id is not None
                ):
                    winner_spec = next(
                        (
                            s
                            for s in all_specs
                            if s.candidate_id == selection_record.selected_candidate_id
                        ),
                        None,
                    )
                    if winner_spec is not None:
                        try:
                            import pandas as pd

                            from agentic_automl.artifacts import (
                                issue_packaging_authorization,
                            )
                            from agentic_automl.pipelines import build_and_assemble_pipeline
                            from agentic_automl.storage import validate_managed_path
                            from agentic_automl.training import TrainingExecutor

                            ds_path = validate_managed_path(
                                self._workspace,
                                dataset_relative_path,
                                must_exist=True,
                            )
                            header_arg = 0 if user_request.parsing.has_header else None
                            df_full = pd.read_csv(
                                ds_path,
                                sep=user_request.parsing.delimiter,
                                encoding=user_request.parsing.encoding,
                                header=header_arg,
                            )
                            assembled = build_and_assemble_pipeline(
                                winner_spec,
                                dataset_profile=dataset_profile,
                                task_assessment=task_assessment,
                            )
                            final_job = TrainingJobRequest(
                                run_id=run_id,
                                experiment_id=selection_record.selected_experiment_id,
                                candidate_id=selection_record.selected_candidate_id,
                                correlation_id=correlation_id,
                                spec=winner_spec,
                                dataset_reference=dataset_profile.dataset_reference,
                                target_column=winner_spec.target_column,
                                task_type=winner_spec.task_type,
                                primary_metric=selection_record.policy.primary_metric,
                                evaluation_scope=EvaluationScope.DEVELOPMENT_VALIDATION,
                                split_config=eff_split,
                                random_seed=random_seed,
                                dataset_delimiter=user_request.parsing.delimiter,
                                dataset_encoding=user_request.parsing.encoding,
                                dataset_has_header=user_request.parsing.has_header,
                            )
                            fitted_pipe = TrainingExecutor().fit_finalized_selected_pipeline(
                                final_job,
                                assembled=assembled,
                                df=df_full,
                                selected_candidate_id=selection_record.selected_candidate_id,
                                selection_locked=selection_record.selection_locked,
                                locked_config_hash=selection_record.locked_config_hash,
                            )
                            full_hash = assembled.result.full_config_hash or (
                                winner_spec.config_hash()
                            )
                            pkg_auth = issue_packaging_authorization(
                                run_id=run_id,
                                selection_record_id=selection_record.selection_record_id,
                                candidate_id=selection_record.selected_candidate_id,
                                experiment_id=selection_record.selected_experiment_id,
                                dataset_reference=dataset_profile.dataset_reference,
                                pipeline_config_hash=full_hash,
                            )
                            winner_tr = next(
                                (
                                    tr
                                    for tr in [
                                        *all_training_results,
                                        *(
                                            h.best_training_result
                                            for h in all_hpo_summaries
                                            if h.best_training_result is not None
                                        ),
                                    ]
                                    if tr.candidate_id == selection_record.selected_candidate_id
                                ),
                                None,
                            )
                            winner_plan = plan_by_candidate.get(
                                selection_record.selected_candidate_id
                            )
                            rep_ref = (
                                rendered_report.html_artifact_ref
                                if rendered_report is not None
                                else None
                            )
                            summary, _, ver_report, f3_ref = eff_artifact_mgr.package_and_verify(
                                pipeline=fitted_pipe,
                                spec=winner_spec,
                                selection_record=selection_record,
                                authorization=pkg_auth,
                                run_id=run_id,
                                experiment_id=selection_record.selected_experiment_id,
                                correlation_id=correlation_id,
                                pipeline_config_hash=full_hash,
                                model_family=(
                                    winner_plan.model.model_family
                                    if winner_plan is not None
                                    else None
                                ),
                                dataset_profile=dataset_profile,
                                report_reference=rep_ref,
                                random_seed=random_seed,
                                config_reference=initial_ctx.config_reference,
                                validation_score=(
                                    winner_tr.validation_metrics.primary_score
                                    if winner_tr is not None
                                    and winner_tr.validation_metrics is not None
                                    else None
                                ),
                                validation_protocol=(
                                    winner_tr.metric_identity.validation_protocol.value
                                    if winner_tr is not None
                                    and winner_tr.metric_identity is not None
                                    else None
                                ),
                                split_id=(
                                    winner_tr.metric_identity.split_id
                                    if winner_tr is not None
                                    and winner_tr.metric_identity is not None
                                    else None
                                ),
                            )
                            diagnostics["artifact_id"] = summary.artifact_id
                            diagnostics["artifact_verified"] = ver_report.verified
                            diagnostics["packaging_status"] = (
                                "verified" if ver_report.verified else "failed"
                            )
                            if ver_report.verified and f3_ref is not None:
                                verified_artifact_refs.append(f3_ref)
                            elif ver_report.error is not None:
                                diagnostics["packaging_error"] = ver_report.error.message
                                warnings.append(
                                    f"Artifact verification failed: {ver_report.error.message}"
                                )
                        except Exception as exc:  # noqa: BLE001
                            err_msg = f"S3 packaging failed: {type(exc).__name__}"
                            diagnostics["packaging_status"] = "failed"
                            diagnostics["packaging_error"] = err_msg
                            warnings.append(err_msg)

        except AgentError as exc:
            fatal_error = exc.error_info
            warnings.append(exc.error_info.message)
        except Exception as exc:
            fatal_error = make_agent_error(
                AgentErrorCode.RUN_FAILED,
                f"Workflow failed unexpectedly: {type(exc).__name__}",
                category=ErrorCategory.INTERNAL,
                run_id=run_id,
                correlation_id=correlation_id,
            )
            warnings.append(fatal_error.message)
        finally:
            if lease is not None and dataset_manager is not None:
                dataset_manager.release_lease(lease.lease_id, reason="run_finished")

        cands_final = self._state.get_candidates(run_id)
        succ_n = sum(1 for c in cands_final if c.state == CandidateState.SUCCEEDED)
        fail_n = sum(
            1
            for c in cands_final
            if c.state
            in {
                CandidateState.VALIDATION_FAILED,
                CandidateState.RUNTIME_FAILED,
                CandidateState.RESOURCE_EXHAUSTED,
                CandidateState.TIMED_OUT,
            }
        )
        if deadline.is_run_expired():
            timed_out = True
        terminal_state = resolve_terminal_run_state(
            cancelled=cancel_ev.is_set(),
            timed_out=timed_out,
            succeeded_count=succ_n,
            failed_count=fail_n,
            warnings=warnings,
            fatal_error=fatal_error,
        )

        cur_state, cur_ver = self._state.get_run_state(run_id)
        if not self._state.is_terminal(run_id):
            proposal = None
            if selection_record is not None and selection_record.selected_candidate_id:
                proposal = ContextUpdateProposal(
                    source_snapshot_id=self._state.get_latest_snapshot(run_id).snapshot_id,
                    producer="A1",
                    active_candidate_id=selection_record.selected_candidate_id,
                    active_experiment_id=selection_record.selected_experiment_id,
                )
            _, cur_ver, _ = self._state.transition_run(
                run_id,
                to_state=terminal_state,
                expected_version=cur_ver,
                idempotency_key=f"step_term:{run_id}",
                reason=f"Workflow finalized with outcome {terminal_state.value}",
                proposal=proposal,
                error=fatal_error,
            )

        result_record = WorkflowRunRecord(
            run_id=run_id,
            correlation_id=correlation_id,
            request_id=user_request.request_id,
            state=self._state.get_run_state(run_id)[0],
            version=self._state.get_run_state(run_id)[1],
            snapshot=self._state.get_latest_snapshot(run_id),
            budget_policy=policy,
            budget_consumption=budget_mgr.consumption,
            candidates=self._state.get_candidates(run_id),
            cancellation=self._cancel.get_record(run_id),
            selection_record=selection_record,
            report=rendered_report,
            warnings=tuple(warnings),
            error=fatal_error,
            transitions=self._state.get_transitions(run_id),
            events=self._state.get_events(run_id),
            diagnostics=diagnostics,
            finished_at=utc_now(),
        )

        if self._experiment_repository is not None:
            try:
                traces = (
                    experience_bundle.influence_traces
                    if experience_bundle is not None
                    else ()
                )
                self._experiment_repository.persist_workflow_run(
                    run_record=result_record,
                    dataset_profile=dataset_profile,
                    task_type=task_assessment.task_interpretation.task_type.value,
                    objective_sanitized=user_request.objective_original,
                    plans=tuple(all_generated_plans.values()),
                    training_results=all_training_results,
                    hpo_summaries=all_hpo_summaries,
                    final_test_result=(
                        selection_record.final_test_result
                        if selection_record is not None
                        else None
                    ),
                    report=rendered_report,
                    privacy_assessment=privacy_assessment,
                    access_context=access_context,
                    influence_traces=traces,
                    extra_artifacts=tuple(verified_artifact_refs),
                )
                diagnostics["e1_persisted"] = True
                result_record = result_record.model_copy(
                    update={"diagnostics": dict(diagnostics)}
                )
            except Exception as exc:  # noqa: BLE001
                err_msg = f"E1 persistence failed: {type(exc).__name__}"
                diagnostics["e1_persisted"] = False
                diagnostics["e1_persistence_error"] = err_msg
                result_record = result_record.model_copy(
                    update={
                        "warnings": (*result_record.warnings, err_msg),
                        "diagnostics": dict(diagnostics),
                    }
                )

        return result_record
