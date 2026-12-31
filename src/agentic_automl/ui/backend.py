"""S1.1–S1.4 & S3.4 Workspace backend adapter coordinating D1, A1, E1, M5, and S3."""

from __future__ import annotations

import contextlib
import threading
import uuid
from dataclasses import dataclass, field

from agentic_automl.agents import (
    TERMINAL_RUN_STATES,
    AgentError,
    AgentSettings,
    AutoMLOrchestrator,
    RunBudgetPolicy,
    RunState,
    WorkflowRunRecord,
)
from agentic_automl.artifacts import (
    ArtifactManager,
    ArtifactSummary,
    ExportedPackageBundle,
)
from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import ArtifactKind
from agentic_automl.data import (
    DataError,
    DatasetLifecycleState,
    DatasetManager,
    DatasetProfiler,
    DatasetRecord,
    DuplicateResolutionChoice,
    IntakeResult,
    NormalizedUserRequest,
    ParsingConfirmation,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.evaluation import ReliabilityAssessmentResult
from agentic_automl.hpo import HPOSummaryResult, OptimizationController
from agentic_automl.llm import LLMProvider
from agentic_automl.memory import (
    ExperimentRepository,
    MemoryAccessContext,
    MemoryError,
    MemoryErrorCode,
    RunLineageBundle,
)
from agentic_automl.privacy import PrivacyController
from agentic_automl.sandbox import SandboxManager, SandboxSettings
from agentic_automl.storage import validate_managed_path
from agentic_automl.training import SplitConfig, TrainingController, TrainingResult
from agentic_automl.ui.results_presenter import build_results_dashboard
from agentic_automl.ui.sanitization import build_safe_error_view, sanitize_ui_text
from agentic_automl.ui.schemas import (
    BudgetVisibilityView,
    CancellationRequestResult,
    CancellationRequestStatus,
    CandidateStatusView,
    ErrorViewModel,
    HistoryPageView,
    HistoryRowView,
    ResultsDashboardView,
    RunEventView,
    RunNavigationTarget,
    RunStatusView,
    SubmissionReceipt,
    TaskSubmissionDraft,
    ValidationSummaryView,
)
from agentic_automl.ui.settings import UISettings


@dataclass
class _LiveRunBundle:
    run_id: str
    correlation_id: str
    request_id: str
    state: str = "QUEUED"
    record: WorkflowRunRecord | None = None
    training_results: tuple[TrainingResult, ...] = ()
    hpo_summaries: tuple[HPOSummaryResult, ...] = ()
    reliability_results: tuple[ReliabilityAssessmentResult, ...] = ()
    background_error: ErrorViewModel | None = None
    thread: threading.Thread | None = None


@dataclass
class _TrackedRunState:
    highest_version: int = -1
    seen_event_keys: set[tuple[str, str, str]] = field(default_factory=set)
    last_view: RunStatusView | None = None


class RunProgressTracker:
    """S1.2 monotonic, run-isolated progress/event deduplicator preventing stale regression."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._runs: dict[str, _TrackedRunState] = {}

    def apply(self, view: RunStatusView) -> RunStatusView:
        """Accept only non-regressing status versions for view.run_id and deduplicate events."""
        with self._lock:
            tracker = self._runs.setdefault(view.run_id, _TrackedRunState())
            if (
                tracker.last_view is not None
                and view.service_available
                and view.state_version < tracker.highest_version
            ):
                return tracker.last_view

            deduped: list[RunEventView] = []
            local_seen: set[tuple[str, str, str]] = set()
            for ev in view.events:
                key = (ev.event_type, ev.producer, ev.occurred_at.isoformat())
                if key not in local_seen:
                    local_seen.add(key)
                    tracker.seen_event_keys.add(key)
                    deduped.append(ev)

            cleaned = view.model_copy(update={"events": tuple(deduped)})
            if cleaned.service_available:
                tracker.highest_version = max(tracker.highest_version, cleaned.state_version)
                tracker.last_view = cleaned
            return cleaned


class WorkspaceBackendService:
    """Thin S1/S2 presentation backend coordinating D1, A1, E1, M5, and S3 without owning ML."""

    def __init__(
        self,
        workspace: ManagedWorkspace,
        *,
        settings: UISettings | None = None,
        agent_settings: AgentSettings | None = None,
        sandbox_settings: SandboxSettings | None = None,
        dataset_manager: DatasetManager | None = None,
        dataset_profiler: DatasetProfiler | None = None,
        task_analyzer: TaskAnalyzer | None = None,
        privacy_controller: PrivacyController | None = None,
        llm_provider: LLMProvider | None = None,
        experiment_repository: ExperimentRepository | None = None,
        artifact_manager: ArtifactManager | None = None,
        training_controller: TrainingController | None = None,
        optimization_controller: OptimizationController | None = None,
        orchestrator: AutoMLOrchestrator | None = None,
    ) -> None:
        self._workspace = workspace
        self._settings = settings if settings is not None else UISettings()
        self._agent_settings = agent_settings if agent_settings is not None else AgentSettings()
        self._sandbox_settings = (
            sandbox_settings if sandbox_settings is not None else SandboxSettings()
        )
        self._dataset_manager = (
            dataset_manager if dataset_manager is not None else DatasetManager(workspace)
        )
        self._profiler = (
            dataset_profiler if dataset_profiler is not None else DatasetProfiler()
        )
        self._task_analyzer = task_analyzer if task_analyzer is not None else TaskAnalyzer()
        self._privacy = (
            privacy_controller
            if privacy_controller is not None
            else PrivacyController(workspace, self._dataset_manager)
        )
        self._owns_repo = experiment_repository is None
        self._repo = (
            experiment_repository
            if experiment_repository is not None
            else ExperimentRepository(workspace)
        )
        self._artifact_mgr = (
            artifact_manager if artifact_manager is not None else ArtifactManager(workspace)
        )

        if training_controller is not None:
            self._training = training_controller
        else:
            sbx = SandboxManager(workspace, settings=self._sandbox_settings)
            self._training = TrainingController(sbx)

        self._hpo = (
            optimization_controller
            if optimization_controller is not None
            else OptimizationController(self._training)
        )
        self._orchestrator = (
            orchestrator
            if orchestrator is not None
            else AutoMLOrchestrator(
                workspace=workspace,
                settings=self._agent_settings,
                llm_provider=llm_provider,
                privacy_controller=self._privacy,
                training_controller=self._training,
                optimization_controller=self._hpo,
                experiment_repository=self._repo,
                artifact_manager=self._artifact_mgr,
            )
        )

        self._lock = threading.RLock()
        self._submissions_by_key: dict[str, SubmissionReceipt] = {}
        self._live_runs: dict[str, _LiveRunBundle] = {}

    @property
    def workspace(self) -> ManagedWorkspace:
        return self._workspace

    @property
    def settings(self) -> UISettings:
        return self._settings

    @property
    def dataset_manager(self) -> DatasetManager:
        return self._dataset_manager

    @property
    def experiment_repository(self) -> ExperimentRepository:
        return self._repo

    @property
    def artifact_manager(self) -> ArtifactManager:
        return self._artifact_mgr

    @property
    def orchestrator(self) -> AutoMLOrchestrator:
        return self._orchestrator

    def close(self) -> None:
        if self._owns_repo:
            self._repo.close()

    def _access_context(self) -> MemoryAccessContext:
        return MemoryAccessContext(
            user_id=self._settings.default_user_id,
            project_id=self._settings.default_project_id,
        )

    # ------------------------------------------------------------------
    # S1.1 — Dataset Intake, Validation, Budgets & Idempotent Submission
    # ------------------------------------------------------------------

    def get_budget_visibility(self) -> BudgetVisibilityView:
        """Expose configured A1/P4 limits without allowing UI bypass."""
        return BudgetVisibilityView(
            run_timeout_seconds=self._agent_settings.a1_default_run_timeout_seconds,
            task_timeout_seconds=self._agent_settings.a1_default_task_timeout_seconds,
            max_candidates=self._agent_settings.a1_max_candidates,
            max_total_experiments=self._agent_settings.a1_max_total_experiments,
            max_llm_calls=self._agent_settings.a1_max_llm_calls,
            max_revisions=self._agent_settings.a1_max_revisions,
            cpu_limit=self._sandbox_settings.default_cpu_limit,
            memory_mb=self._sandbox_settings.default_memory_mb,
        )

    def ingest_uploaded_csv(
        self,
        raw_bytes: bytes,
        *,
        filename: str,
        dataset_name: str | None = None,
        parsing_confirmation: ParsingConfirmation | None = None,
        duplicate_choice: DuplicateResolutionChoice | None = None,
    ) -> IntakeResult:
        """Delegate CSV upload intake strictly to D1 DatasetManager."""
        if len(raw_bytes) > self._settings.max_upload_bytes:
            raise ValueError(
                f"Uploaded file exceeds configured UI max_upload_bytes "
                f"({self._settings.max_upload_bytes} bytes)"
            )
        return self._dataset_manager.ingest_bytes(
            raw_bytes,
            filename=filename,
            dataset_name=dataset_name,
            parsing_confirmation=parsing_confirmation,
            duplicate_choice=duplicate_choice,
        )

    def list_available_datasets(self) -> tuple[DatasetRecord, ...]:
        """List D1 datasets with at least one AVAILABLE version."""
        datasets = self._dataset_manager.list_datasets()
        available: list[DatasetRecord] = []
        for ds in datasets:
            if ds.lifecycle_state == DatasetLifecycleState.AVAILABLE and any(
                v.lifecycle_state == DatasetLifecycleState.AVAILABLE for v in ds.versions
            ):
                available.append(ds)
        return tuple(available)

    def get_dataset_columns(self, dataset_id: str, version_id: str) -> tuple[str, ...]:
        ver = self._dataset_manager.get_version(dataset_id, version_id)
        return ver.parsing.column_names

    def validate_and_normalize_task(
        self,
        draft: TaskSubmissionDraft,
        *,
        request_id: str | None = None,
    ) -> ValidationSummaryView:
        """Delegate target/objective validation strictly to D1 contracts."""
        req_id = request_id or f"req_{uuid.uuid4().hex[:12]}"
        try:
            ver = self._dataset_manager.get_version(draft.dataset_id, draft.version_id)
            hint_override = None
            if draft.task_hint_override and draft.task_hint_override.strip():
                hint_override = SupportedTaskHint(draft.task_hint_override.strip().lower())
            prefs = None
            if (
                draft.timeout_seconds is not None
                or draft.max_candidates is not None
                or draft.max_trials is not None
            ):
                from agentic_automl.data import ResourcePreferences

                prefs = ResourcePreferences(
                    timeout_seconds=draft.timeout_seconds,
                    max_candidates=draft.max_candidates,
                    max_trials=draft.max_trials,
                )
            norm = build_normalized_request(
                request_id=req_id,
                version_record=ver,
                objective_original=draft.objective_original,
                target_column=draft.target_column,
                target_confirmed_by_user=draft.target_confirmed_by_user,
                task_hint_override=hint_override,
                metric_preference=(
                    draft.metric_preference.strip()
                    if draft.metric_preference and draft.metric_preference.strip()
                    else None
                ),
                resource_preferences=prefs,
            )
            return ValidationSummaryView(
                valid=True,
                normalized_request=norm,
                task_hint=norm.task_hint.value,
                target_column=norm.target_column,
                dataset_id=ver.dataset_id,
                version_id=ver.version_id,
                row_count=ver.parsing.row_count,
                column_count=ver.parsing.column_count,
            )
        except DataError as exc:
            return ValidationSummaryView(
                valid=False,
                error=build_safe_error_view(exc.error_info),
            )
        except ValueError as exc:
            return ValidationSummaryView(
                valid=False,
                error=build_safe_error_view(None, fallback_message=str(exc)),
            )

    def _run_background_worker(
        self,
        *,
        run_id: str,
        correlation_id: str,
        user_request: NormalizedUserRequest,
        draft: TaskSubmissionDraft,
        split_config: SplitConfig | None,
        budget_policy: RunBudgetPolicy | None,
    ) -> None:
        try:
            ver = self._dataset_manager.get_version(draft.dataset_id, draft.version_id)
            profile = self._profiler.profile_dataset(
                self._dataset_manager,
                dataset_id=draft.dataset_id,
                version_id=draft.version_id,
                target_column=user_request.target_column,
            )
            task_assessment = self._task_analyzer.assess(
                user_request,
                profile,
                run_id=run_id,
            )
            privacy_assessment = self._privacy.assess_and_sanitize(
                dataset_id=draft.dataset_id,
                version_id=draft.version_id,
                profile=profile,
                run_id=run_id,
            )
            record = self._orchestrator.run_workflow(
                run_id=run_id,
                correlation_id=correlation_id,
                user_request=user_request,
                dataset_profile=profile,
                task_assessment=task_assessment,
                privacy_assessment=privacy_assessment,
                dataset_relative_path=ver.storage_locator,
                dataset_manager=self._dataset_manager,
                budget_policy=budget_policy,
                split_config=split_config,
                enable_hpo=draft.enable_hpo,
                run_final_test=draft.run_final_test,
                package_final_artifact=draft.package_final_artifact,
                access_context=self._access_context(),
                disable_memory_influence=draft.disable_memory_influence,
            )
            with self._lock:
                bundle = self._live_runs[run_id]
                bundle.state = record.state.value
                bundle.record = record
        except Exception as exc:  # noqa: BLE001
            err_vm = build_safe_error_view(
                getattr(exc, "error_info", None),
                fallback_message=f"Run execution failed: {type(exc).__name__}",
            )
            with self._lock:
                bundle = self._live_runs[run_id]
                bundle.state = RunState.FAILED.value
                bundle.background_error = err_vm

    def submit_run(
        self,
        draft: TaskSubmissionDraft,
        *,
        idempotency_key: str,
        request_id: str | None = None,
        run_in_background: bool = True,
        split_config: SplitConfig | None = None,
        budget_policy: RunBudgetPolicy | None = None,
    ) -> SubmissionReceipt:
        """Validate via D1, deduplicate by idempotency_key, and launch A1 workflow."""
        cleaned_key = idempotency_key.strip()
        if not cleaned_key:
            raise ValueError("idempotency_key must not be empty")

        with self._lock:
            existing = self._submissions_by_key.get(cleaned_key)
            if existing is not None:
                return existing.model_copy(update={"deduplicated": True})

        req_id = request_id or f"req_{uuid.uuid4().hex[:12]}"
        val = self.validate_and_normalize_task(draft, request_id=req_id)
        if not val.valid or val.normalized_request is None:
            msg = val.error.message if val.error is not None else "Invalid task submission"
            raise ValueError(msg)

        run_id = f"run_{uuid.uuid4().hex[:12]}"
        corr_id = f"corr_{uuid.uuid4().hex[:12]}"
        receipt = SubmissionReceipt(
            request_id=req_id,
            run_id=run_id,
            correlation_id=corr_id,
            idempotency_key=cleaned_key,
            deduplicated=False,
            initial_state="QUEUED" if run_in_background else RunState.INITIALIZED.value,
        )

        bundle = _LiveRunBundle(
            run_id=run_id,
            correlation_id=corr_id,
            request_id=req_id,
            state=receipt.initial_state,
        )
        with self._lock:
            if cleaned_key in self._submissions_by_key:
                return self._submissions_by_key[cleaned_key].model_copy(
                    update={"deduplicated": True}
                )
            self._submissions_by_key[cleaned_key] = receipt
            self._live_runs[run_id] = bundle

        if run_in_background:
            thread = threading.Thread(
                target=self._run_background_worker,
                kwargs={
                    "run_id": run_id,
                    "correlation_id": corr_id,
                    "user_request": val.normalized_request,
                    "draft": draft,
                    "split_config": split_config,
                    "budget_policy": budget_policy,
                },
                daemon=True,
                name=f"automl-{run_id}",
            )
            bundle.thread = thread
            thread.start()
        else:
            self._run_background_worker(
                run_id=run_id,
                correlation_id=corr_id,
                user_request=val.normalized_request,
                draft=draft,
                split_config=split_config,
                budget_policy=budget_policy,
            )

        return receipt

    def wait_for_run(self, run_id: str, *, timeout_seconds: float = 30.0) -> None:
        """Wait for a background run thread to complete (used by tests/CLI)."""
        with self._lock:
            bundle = self._live_runs.get(run_id)
            thread = bundle.thread if bundle is not None else None
        if thread is not None:
            thread.join(timeout=timeout_seconds)

    # ------------------------------------------------------------------
    # S1.2 & S1.3 — Authoritative Status, Progress & Cooperative Cancellation
    # ------------------------------------------------------------------

    def get_run_status(
        self,
        run_id: str,
        *,
        tracker: RunProgressTracker | None = None,
    ) -> RunStatusView:
        """Retrieve authoritative A1/E1 status without fabricating progress."""
        view = self._build_raw_run_status(run_id)
        if tracker is not None:
            return tracker.apply(view)
        return view

    def _build_raw_run_status(self, run_id: str) -> RunStatusView:
        state_svc = self._orchestrator.state_service
        with self._lock:
            live_bundle = self._live_runs.get(run_id)

        # 1. Try authoritative live A1 state service first.
        try:
            a1_state, a1_ver = state_svc.get_run_state(run_id)
            cands = state_svc.get_candidates(run_id)
            events = state_svc.get_events(run_id)
            cancel_rec = self._orchestrator.cancellation_coordinator.get_record(run_id)
            rec = live_bundle.record if live_bundle is not None else None
            pkg_status = (
                str(rec.diagnostics.get("packaging_status"))
                if rec is not None and "packaging_status" in rec.diagnostics
                else None
            )
            pkg_err = (
                build_safe_error_view(
                    None, fallback_message=str(rec.diagnostics.get("packaging_error"))
                )
                if rec is not None and rec.diagnostics.get("packaging_error")
                else None
            )
            art_id = (
                str(rec.diagnostics.get("artifact_id"))
                if rec is not None and rec.diagnostics.get("artifact_id")
                else None
            )
            ev_views = tuple(
                RunEventView(
                    event_type=ev.event_type,
                    category=ev.category.value,
                    producer=ev.producer,
                    occurred_at=ev.occurred_at,
                    summary=sanitize_ui_text(
                        str(ev.payload.get("to_state") or ev.payload.get("status") or ev.event_type)
                    ),
                )
                for ev in events
            )
            cand_views = tuple(
                CandidateStatusView(
                    candidate_id=c.candidate_id,
                    estimator_id=c.estimator_id,
                    state=c.state.value,
                    primary_score=c.primary_score,
                    error=build_safe_error_view(c.error),
                )
                for c in cands
            )
            err_vm = build_safe_error_view(rec.error) if rec is not None and rec.error else None
            return RunStatusView(
                run_id=run_id,
                correlation_id=(
                    live_bundle.correlation_id if live_bundle is not None else None
                ),
                state=a1_state.value,
                state_version=a1_ver,
                is_terminal=(a1_state in TERMINAL_RUN_STATES),
                progress_available=bool(ev_views),
                progress_message=(
                    f"Latest authoritative event: {ev_views[-1].event_type}"
                    if ev_views
                    else "Progress updates unavailable"
                ),
                current_stage=a1_state.value,
                candidates=cand_views,
                events=ev_views,
                warnings=tuple(sanitize_ui_text(w) for w in rec.warnings) if rec else (),
                error_view=err_vm,
                cancellation_status=cancel_rec.phase.value,
                packaging_status=pkg_status,
                packaging_error_view=pkg_err,
                artifact_id=art_id,
                service_available=True,
            )
        except AgentError:
            pass

        # 2. Check queued/pre-A1 live bundle if run hasn't entered WorkflowStateService yet.
        if live_bundle is not None and live_bundle.record is None:
            is_term = live_bundle.state == RunState.FAILED.value
            return RunStatusView(
                run_id=run_id,
                correlation_id=live_bundle.correlation_id,
                state=live_bundle.state,
                state_version=0,
                is_terminal=is_term,
                progress_available=False,
                progress_message=(
                    "Run failed during initialization"
                    if is_term
                    else "Progress updates unavailable (waiting for A1 initialization)"
                ),
                current_stage=live_bundle.state,
                error_view=live_bundle.background_error,
                service_available=True,
            )

        # 3. Fallback to persisted E1 history + authoritative S3 artifact status.
        try:
            lineage = self._repo.get_run_lineage(run_id, access_context=self._access_context())
        except MemoryError as exc:
            if exc.error_info.code == MemoryErrorCode.NOT_FOUND.value:
                return RunStatusView(
                    run_id=run_id,
                    state="NOT_FOUND",
                    state_version=0,
                    is_terminal=True,
                    progress_available=False,
                    progress_message="Run status unavailable (run not found)",
                    current_stage="NOT_FOUND",
                    error_view=build_safe_error_view(exc.error_info),
                    service_available=True,
                )
            return RunStatusView(
                run_id=run_id,
                state="UNAVAILABLE",
                state_version=0,
                is_terminal=False,
                progress_available=False,
                progress_message="Run status temporarily unavailable",
                current_stage="UNAVAILABLE",
                error_view=build_safe_error_view(exc.error_info),
                service_available=False,
            )
        except Exception as exc:  # noqa: BLE001
            return RunStatusView(
                run_id=run_id,
                state="UNAVAILABLE",
                state_version=0,
                is_terminal=False,
                progress_available=False,
                progress_message="Run status service temporarily unavailable",
                current_stage="UNAVAILABLE",
                error_view=build_safe_error_view(
                    None, fallback_message=f"Status lookup failed: {type(exc).__name__}"
                ),
                service_available=False,
            )

        ev_views = tuple(
            RunEventView(
                event_type=ev.event_type,
                category=ev.category,
                producer=ev.producer,
                occurred_at=ev.occurred_at,
                summary=sanitize_ui_text(
                    str(ev.payload.get("to_state") or ev.payload.get("status") or ev.event_type)
                ),
            )
            for ev in lineage.events
        )
        s3_arts = self.list_run_artifacts(run_id)
        pkg_status = s3_arts[-1].lifecycle_state.value if s3_arts else None
        pkg_err = (
            build_safe_error_view(s3_arts[-1].verification_error)
            if s3_arts and s3_arts[-1].verification_error is not None
            else None
        )
        is_term = lineage.run.lifecycle_status in {s.value for s in TERMINAL_RUN_STATES}
        return RunStatusView(
            run_id=run_id,
            correlation_id=lineage.run.correlation_id,
            state=lineage.run.lifecycle_status,
            state_version=len(lineage.events),
            is_terminal=is_term,
            progress_available=bool(ev_views),
            progress_message=(
                f"Persisted event count: {len(ev_views)}"
                if ev_views
                else "Progress updates unavailable"
            ),
            current_stage=lineage.run.lifecycle_status,
            events=ev_views,
            error_view=(
                build_safe_error_view(
                    None, fallback_message=lineage.failures[-1].diagnostic_summary
                )
                if lineage.failures
                else None
            ),
            packaging_status=pkg_status,
            packaging_error_view=pkg_err,
            artifact_id=s3_arts[-1].artifact_id if s3_arts else None,
            service_available=True,
        )

    def request_cancellation(
        self,
        run_id: str,
        *,
        reason: str = "User requested cancellation",
    ) -> CancellationRequestResult:
        """Route cancellation request to A1 without claiming completion until A1 confirms."""
        state_svc = self._orchestrator.state_service
        cancel_coord = self._orchestrator.cancellation_coordinator
        try:
            cur_state, _ = state_svc.get_run_state(run_id)
        except AgentError:
            # Check persisted E1 state if run already finalized and only in SQLite.
            try:
                e1_run = self._repo.get_run(run_id, access_context=self._access_context())
            except MemoryError:
                return CancellationRequestResult(
                    run_id=run_id,
                    status=CancellationRequestStatus.REJECTED_NOT_FOUND,
                    authoritative_run_state=None,
                    message=f"Run '{run_id}' was not found.",
                )
            if e1_run.lifecycle_status == RunState.CANCELLED.value:
                return CancellationRequestResult(
                    run_id=run_id,
                    status=CancellationRequestStatus.CONFIRMED_CANCELLED,
                    authoritative_run_state=e1_run.lifecycle_status,
                    idempotent_repeat=True,
                    message="Run is confirmed CANCELLED by A1.",
                )
            return CancellationRequestResult(
                run_id=run_id,
                status=CancellationRequestStatus.REJECTED_ALREADY_TERMINAL,
                authoritative_run_state=e1_run.lifecycle_status,
                message=(
                    f"Cannot cancel run in terminal state '{e1_run.lifecycle_status}'."
                ),
            )

        if cur_state == RunState.CANCELLED:
            return CancellationRequestResult(
                run_id=run_id,
                status=CancellationRequestStatus.CONFIRMED_CANCELLED,
                authoritative_run_state=cur_state.value,
                idempotent_repeat=True,
                message="A1 confirmed cancellation completed.",
            )
        if cur_state in TERMINAL_RUN_STATES:
            return CancellationRequestResult(
                run_id=run_id,
                status=CancellationRequestStatus.REJECTED_ALREADY_TERMINAL,
                authoritative_run_state=cur_state.value,
                message=(
                    f"Cancellation rejected: run already in terminal state '{cur_state.value}'."
                ),
            )

        already_requested = cancel_coord.is_cancelled(run_id) or cur_state == RunState.CANCELLING
        self._orchestrator.request_cancellation(run_id, reason=reason)
        post_state, _ = state_svc.get_run_state(run_id)
        if post_state == RunState.CANCELLED:
            return CancellationRequestResult(
                run_id=run_id,
                status=CancellationRequestStatus.CONFIRMED_CANCELLED,
                authoritative_run_state=post_state.value,
                idempotent_repeat=already_requested,
                message="A1 confirmed cancellation completed.",
            )
        return CancellationRequestResult(
            run_id=run_id,
            status=CancellationRequestStatus.ACCEPTED_PENDING,
            authoritative_run_state=post_state.value,
            idempotent_repeat=already_requested,
            message=(
                "Cancellation request accepted by A1 and pending cooperative cleanup."
                if not already_requested
                else "Cancellation already requested; awaiting A1 confirmation."
            ),
        )

    # ------------------------------------------------------------------
    # S1.4 & S3.4 — E1-Backed History, S2 Results, M5 Report, S3 Artifacts
    # ------------------------------------------------------------------

    def list_run_history(
        self,
        *,
        status: str | None = None,
        task_type: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> HistoryPageView:
        """Query persisted run history directly from E1 (no duplicate UI history store)."""
        eff_limit = limit if limit is not None else self._settings.history_page_size
        try:
            paged = self._repo.list_runs(
                access_context=self._access_context(),
                status=status,
                task_type=task_type,
                limit=eff_limit,
                offset=offset,
            )
        except Exception as exc:  # noqa: BLE001
            return HistoryPageView(
                rows=(),
                total_count=0,
                limit=eff_limit,
                offset=offset,
                has_more=False,
                service_available=False,
                error_view=build_safe_error_view(
                    getattr(exc, "error_info", None),
                    fallback_message=f"History service unavailable: {type(exc).__name__}",
                ),
            )

        rows: list[HistoryRowView] = []
        for run in paged.runs:
            s3_arts = self.list_run_artifacts(run.run_id)
            best_s3 = s3_arts[-1] if s3_arts else None
            rep_art_id: str | None = None
            rep_avail = False
            try:
                e1_arts = self._repo.query_artifacts(
                    run.run_id,
                    access_context=self._access_context(),
                    verify_availability=False,
                )
                for art in e1_arts:
                    if art.kind in {ArtifactKind.REPORT_HTML, ArtifactKind.REPORT_JSON}:
                        rep_avail = art.availability_state.value == "available"
                        if art.kind == ArtifactKind.REPORT_HTML or rep_art_id is None:
                            rep_art_id = art.artifact_id
            except Exception:  # noqa: BLE001
                pass

            metrics_exist = False
            with contextlib.suppress(Exception):
                metrics_exist = bool(
                    self._repo.query_metrics(
                        run_id=run.run_id,
                        exclude_final_test=False,
                        access_context=self._access_context(),
                        limit=1,
                    )
                )

            nav = RunNavigationTarget(
                run_id=run.run_id,
                results_available=metrics_exist,
                report_available=rep_avail,
                report_artifact_id=rep_art_id,
                artifact_available=(best_s3.verified if best_s3 is not None else False),
                artifact_id=best_s3.artifact_id if best_s3 is not None else None,
                artifact_state=best_s3.lifecycle_state if best_s3 is not None else None,
            )
            rows.append(
                HistoryRowView(
                    run_id=run.run_id,
                    task_type=run.task_type,
                    objective_sanitized=sanitize_ui_text(run.objective_sanitized),
                    lifecycle_status=run.lifecycle_status,
                    primary_metric=run.primary_metric,
                    validation_protocol=run.validation_protocol,
                    dataset_id=run.dataset_descriptor.dataset_id,
                    dataset_version=run.dataset_descriptor.dataset_version,
                    dataset_reference_available=run.dataset_reference_available,
                    selected_candidate_id=run.selected_candidate_id,
                    started_at=run.started_at,
                    finished_at=run.finished_at,
                    navigation=nav,
                )
            )

        return HistoryPageView(
            rows=tuple(rows),
            total_count=paged.total_count,
            limit=paged.limit,
            offset=paged.offset,
            has_more=paged.has_more,
            service_available=True,
        )

    def get_results_dashboard(
        self,
        run_id: str,
        *,
        trials_offset: int = 0,
        trials_limit: int | None = None,
    ) -> ResultsDashboardView:
        """Build S2's five-section dashboard from authoritative live A1 and persisted E1/S3 data."""
        with self._lock:
            live = self._live_runs.get(run_id)
        run_record = live.record if live is not None else None
        lineage: RunLineageBundle | None = None
        try:
            lineage = self._repo.get_run_lineage(
                run_id,
                access_context=self._access_context(),
                include_final_test=True,
                verify_artifacts=True,
            )
        except Exception:  # noqa: BLE001
            lineage = None

        s3_arts = self.list_run_artifacts(run_id)
        best_s3 = s3_arts[-1] if s3_arts else None
        eff_limit = (
            trials_limit if trials_limit is not None else self._settings.max_trials_page_size
        )
        return build_results_dashboard(
            run_id=run_id,
            run_record=run_record,
            lineage_bundle=lineage,
            training_results=live.training_results if live is not None else (),
            hpo_summaries=live.hpo_summaries if live is not None else (),
            selection_record=run_record.selection_record if run_record is not None else None,
            reliability_results=live.reliability_results if live is not None else (),
            report=run_record.report if run_record is not None else None,
            artifact_summary=best_s3,
            trials_offset=trials_offset,
            trials_limit=eff_limit,
        )

    def get_report_content(self, run_id: str) -> tuple[str | None, str | None]:
        """Load persisted M5 HTML and JSON report content safely via workspace locator."""
        with self._lock:
            live = self._live_runs.get(run_id)
        if live is not None and live.record is not None and live.record.report is not None:
            rep = live.record.report
            return rep.html_content, rep.json_content

        html_text: str | None = None
        json_text: str | None = None
        try:
            arts = self._repo.query_artifacts(
                run_id,
                access_context=self._access_context(),
                verify_availability=True,
            )
            for art in arts:
                if art.logical_locator is None:
                    continue
                if art.kind == ArtifactKind.REPORT_HTML and html_text is None:
                    path = validate_managed_path(
                        self._workspace, art.logical_locator, must_exist=True
                    )
                    html_text = path.read_text(encoding="utf-8")
                elif art.kind == ArtifactKind.REPORT_JSON and json_text is None:
                    path = validate_managed_path(
                        self._workspace, art.logical_locator, must_exist=True
                    )
                    json_text = path.read_text(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
        return html_text, json_text

    def list_run_artifacts(self, run_id: str) -> tuple[ArtifactSummary, ...]:
        """Delegate authoritative artifact listing to S3 ArtifactManager."""
        return self._artifact_mgr.list_run_artifacts(
            run_id,
            experiment_repository=self._repo,
            reverify_integrity=True,
        )

    def export_verified_artifact(self, artifact_id: str) -> ExportedPackageBundle:
        """Delegate verified complete-package .zip export strictly to S3 ArtifactManager."""
        return self._artifact_mgr.export_verified_package(artifact_id)
