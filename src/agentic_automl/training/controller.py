"""M1.4 — TrainingController (P4-only Option A dispatch) and ResultCollector."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass

from agentic_automl.contracts import (
    ContractMetadata,
    ErrorCategory,
    ErrorInfo,
    EventCategory,
    RunEvent,
)
from agentic_automl.data import DatasetProfile, TaskUnderstandingAssessment
from agentic_automl.pipelines import build_and_assemble_pipeline
from agentic_automl.sandbox import (
    ExecutionOutcomeStatus,
    ResourceLimits,
    SandboxExecutionPolicy,
    SandboxExecutionRequest,
    SandboxExecutionResult,
    SandboxManager,
    TrainingContextReference,
)
from agentic_automl.training.executor import collect_environment_versions
from agentic_automl.training.metrics import resolve_primary_metric
from agentic_automl.training.schemas import (
    CandidateExecutionEnvelope,
    EvaluationScope,
    FinalTestEvaluationResult,
    M1A4FeedbackSignal,
    TrainingDiagnostics,
    TrainingErrorCode,
    TrainingJobRequest,
    TrainingJobStatus,
    TrainingResult,
    make_training_error,
)
from agentic_automl.training.settings import TrainingSettings

_SANDBOX_STATUS_MAP = {
    ExecutionOutcomeStatus.VALIDATION_REJECTED: (
        TrainingJobStatus.INVALID_CONFIG,
        TrainingErrorCode.INVALID_CONFIG,
        ErrorCategory.VALIDATION,
        True,
        "revise_pipeline_spec",
    ),
    ExecutionOutcomeStatus.POLICY_REJECTED: (
        TrainingJobStatus.INVALID_CONFIG,
        TrainingErrorCode.INVALID_CONFIG,
        ErrorCategory.PRIVACY,
        False,
        "check_sandbox_policy",
    ),
    ExecutionOutcomeStatus.TIMED_OUT: (
        TrainingJobStatus.TIMEOUT,
        TrainingErrorCode.TIMEOUT,
        ErrorCategory.RESOURCE,
        True,
        "reduce_model_complexity_or_split",
    ),
    ExecutionOutcomeStatus.RESOURCE_LIMIT_TERMINATED: (
        TrainingJobStatus.RESOURCE_EXHAUSTED,
        TrainingErrorCode.RESOURCE_EXHAUSTED,
        ErrorCategory.RESOURCE,
        True,
        "choose_lighter_estimator",
    ),
    ExecutionOutcomeStatus.CANCELLED: (
        TrainingJobStatus.CANCELLED,
        TrainingErrorCode.CANCELLED,
        ErrorCategory.EXECUTION,
        False,
        "stop_cancelled",
    ),
    ExecutionOutcomeStatus.INFRASTRUCTURE_FAILED: (
        TrainingJobStatus.FIT_FAILED,
        TrainingErrorCode.SANDBOX_FAILED,
        ErrorCategory.PROVIDER,
        False,
        "check_sandbox_runtime",
    ),
    ExecutionOutcomeStatus.CLEANUP_FAILED: (
        TrainingJobStatus.FIT_FAILED,
        TrainingErrorCode.SANDBOX_FAILED,
        ErrorCategory.PERSISTENCE,
        False,
        "inspect_sandbox_cleanup",
    ),
    ExecutionOutcomeStatus.CANDIDATE_FAILED: (
        TrainingJobStatus.FIT_FAILED,
        TrainingErrorCode.FIT_FAILED,
        ErrorCategory.EXECUTION,
        True,
        "adjust_preprocessing_or_estimator",
    ),
}


@dataclass(frozen=True)
class BatchTrainingSummary:
    """Batch outcome preserving completed candidates alongside failed ones."""

    envelopes: tuple[CandidateExecutionEnvelope, ...]
    completed_results: tuple[TrainingResult, ...]
    failed_results: tuple[TrainingResult, ...]


class ResultCollector:
    """Normalizes M1 worker/P4 sandbox outcomes into typed results, events, and A4 signals."""

    def build_a4_feedback(
        self,
        *,
        job: TrainingJobRequest,
        status: TrainingJobStatus,
        error: ErrorInfo | None = None,
        poor_reason: str | None = None,
    ) -> M1A4FeedbackSignal | None:
        if status == TrainingJobStatus.SUCCEEDED:
            return None
        if status == TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE:
            return M1A4FeedbackSignal(
                run_id=job.run_id,
                candidate_id=job.candidate_id,
                trial_id=job.trial_id,
                status=status,
                correctable=True,
                recommended_action="explore_alternative_family_or_features",
                summary=poor_reason or "Candidate fitted cleanly but scored poorly on validation",
            )
        correctable = status in {
            TrainingJobStatus.INVALID_CONFIG,
            TrainingJobStatus.INCOMPATIBLE_INPUT,
            TrainingJobStatus.FIT_FAILED,
            TrainingJobStatus.METRIC_FAILED,
            TrainingJobStatus.TIMEOUT,
            TrainingJobStatus.RESOURCE_EXHAUSTED,
        }
        return M1A4FeedbackSignal(
            run_id=job.run_id,
            candidate_id=job.candidate_id,
            trial_id=job.trial_id,
            status=status,
            correctable=correctable,
            recommended_action=(
                "revise_candidate_configuration" if correctable else "halt_or_escalate"
            ),
            error_code=error.code if error is not None else None,
            summary=error.message if error is not None else f"Training ended with {status.value}",
        )

    def build_events(
        self,
        *,
        job: TrainingJobRequest,
        training_result: TrainingResult | None,
        final_test_result: FinalTestEvaluationResult | None,
    ) -> tuple[RunEvent, ...]:
        if final_test_result is not None:
            ok = final_test_result.status in {
                TrainingJobStatus.SUCCEEDED,
                TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE,
            }
            return (
                RunEvent(
                    metadata=ContractMetadata(schema_name="f3.run_event", producer="M1"),
                    event_type="m1.final_test.completed" if ok else "m1.final_test.failed",
                    category=EventCategory.EXPERIMENT if ok else EventCategory.ERROR,
                    producer="M1",
                    run_id=job.run_id,
                    correlation_id=job.correlation_id,
                    candidate_id=job.candidate_id,
                    experiment_id=job.experiment_id,
                    payload={
                        "status": final_test_result.status.value,
                        "m3_approval_id": final_test_result.authorization_id,
                        "selection_record_id": final_test_result.selection_record_id,
                        "partition": "final_test",
                    },
                    error=final_test_result.error,
                ),
            )
        if training_result is None:
            return ()
        ok = training_result.status in {
            TrainingJobStatus.SUCCEEDED,
            TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE,
        }
        return (
            RunEvent(
                metadata=ContractMetadata(schema_name="f3.run_event", producer="M1"),
                event_type="m1.training.completed" if ok else "m1.training.failed",
                category=EventCategory.EXPERIMENT if ok else EventCategory.ERROR,
                producer="M1",
                run_id=job.run_id,
                correlation_id=job.correlation_id,
                candidate_id=job.candidate_id,
                experiment_id=job.experiment_id,
                payload={
                    "status": training_result.status.value,
                    "estimator_id": training_result.estimator_id,
                    "is_baseline": training_result.is_baseline,
                    "same_pipeline_object_verified": training_result.same_pipeline_object_verified,
                },
                error=training_result.error,
            ),
        )


class TrainingController:
    """Sole M1 training entrypoint dispatching exclusively through P4 SandboxManager."""

    def __init__(
        self,
        sandbox_manager: SandboxManager,
        settings: TrainingSettings | None = None,
        result_collector: ResultCollector | None = None,
    ) -> None:
        self._sandbox = sandbox_manager
        self._settings = settings if settings is not None else TrainingSettings()
        self._collector = result_collector if result_collector is not None else ResultCollector()

    def _effective_policy(
        self,
        job: TrainingJobRequest,
        policy: SandboxExecutionPolicy | None,
    ) -> SandboxExecutionPolicy:
        sbx_settings = self._sandbox.settings
        base = (
            policy
            if policy is not None
            else SandboxExecutionPolicy(
                image=sbx_settings.approved_image,
                worker_mode="m1_train",
                network_disabled=True,
                non_root_user=sbx_settings.non_root_user,
                limits=ResourceLimits(
                    cpu_limit=sbx_settings.default_cpu_limit,
                    memory_mb=sbx_settings.default_memory_mb,
                    disk_mb=sbx_settings.default_disk_mb,
                    pids_limit=sbx_settings.default_pids_limit,
                    timeout_seconds=sbx_settings.default_timeout_seconds,
                ),
            )
        )
        eff_timeout = base.limits.timeout_seconds
        if job.budget_reference is not None and job.budget_reference.timeout_seconds is not None:
            eff_timeout = min(eff_timeout, float(job.budget_reference.timeout_seconds))
        return base.model_copy(
            update={
                "worker_mode": "m1_train",
                "limits": base.limits.model_copy(update={"timeout_seconds": eff_timeout}),
            }
        )

    def _sandbox_failure_training_result(
        self,
        job: TrainingJobRequest,
        sbx_res: SandboxExecutionResult,
    ) -> TrainingResult:
        mapped_status, mapped_code, mapped_cat, _, _ = _SANDBOX_STATUS_MAP.get(
            sbx_res.status,
            (
                TrainingJobStatus.FIT_FAILED,
                TrainingErrorCode.SANDBOX_FAILED,
                ErrorCategory.EXECUTION,
                False,
                "inspect_failure",
            ),
        )
        msg = (
            sbx_res.error.message
            if sbx_res.error is not None
            else f"Sandbox terminated with status '{sbx_res.status.value}'"
        )
        err = make_training_error(
            mapped_code,
            msg,
            category=mapped_cat,
            cause=sbx_res.error,
        )
        dur = sbx_res.observed_metrics.duration_seconds if sbx_res.observed_metrics else 0.0
        return TrainingResult(
            run_id=job.run_id,
            experiment_id=job.experiment_id,
            candidate_id=job.candidate_id,
            trial_id=job.trial_id,
            correlation_id=job.correlation_id,
            is_baseline=job.is_baseline,
            status=mapped_status,
            dataset_reference=job.dataset_reference,
            target_column=job.target_column,
            task_type=job.task_type,
            pipeline_spec_version=job.spec.spec_version,
            registry_version=job.spec.registry_version,
            pipeline_config_hash=job.spec.config_hash(),
            estimator_id=job.spec.estimator.component_id,
            estimator_params=dict(job.spec.estimator.params),
            diagnostics=TrainingDiagnostics(duration_seconds=dur),
            environment_versions=collect_environment_versions(),
            random_seed=job.random_seed,
            same_pipeline_object_verified=False,
            duration_seconds=dur,
            error=err,
        )

    def execute_job(
        self,
        job: TrainingJobRequest,
        *,
        dataset_profile: DatasetProfile,
        task_assessment: TaskUnderstandingAssessment,
        dataset_relative_path: str,
        policy: SandboxExecutionPolicy | None = None,
        cancel_event: threading.Event | None = None,
    ) -> CandidateExecutionEnvelope:
        """Execute one M1 training or M3-authorized final-test job strictly via P4 sandbox."""
        primary_metric = resolve_primary_metric(
            job.primary_metric,
            job.task_type,
            task_assessment=task_assessment,
        )
        eff_policy = self._effective_policy(job, policy)

        # Host-side P3 pre-flight assembly so P4 validates both host artifact and in-container P3.
        assembled = build_and_assemble_pipeline(
            job.spec,
            dataset_profile=dataset_profile,
            task_assessment=task_assessment,
        )
        use_val_or_test_for_fit = job.evaluation_scope == EvaluationScope.FINAL_TEST
        # Keep P4 training_context compliant with P4.3 policy for dev/val; final test is M3-gated.
        ctx_ref = TrainingContextReference(
            target_column=job.target_column,
            task_type=job.task_type,
            evaluation_metric=primary_metric,
            cv_folds=job.split_config.n_splits or self._settings.default_cv_folds,
            fit_preprocessing_inside_folds=True,
            use_validation_or_test_for_fit=False if not use_val_or_test_for_fit else False,
            dataset_lease_id=None,
        )
        sbx_req = SandboxExecutionRequest(
            run_id=job.run_id,
            candidate_id=job.candidate_id,
            correlation_id=job.correlation_id,
            task_id=job.spec.task_id,
            spec=job.spec,
            dataset_profile=dataset_profile,
            task_assessment=task_assessment,
            dataset_relative_path=dataset_relative_path,
            job_config=job.model_dump(mode="json"),
            training_context=ctx_ref,
            policy=eff_policy,
        )
        sbx_res = self._sandbox.execute(
            sbx_req,
            assembled_artifact=assembled,
            cancel_event=cancel_event,
        )

        w_out = sbx_res.worker_output
        if job.evaluation_scope == EvaluationScope.FINAL_TEST:
            final_res: FinalTestEvaluationResult | None = None
            if "final_test_result" in w_out and isinstance(w_out["final_test_result"], dict):
                final_res = FinalTestEvaluationResult.model_validate(w_out["final_test_result"])
            else:
                assert job.final_test_authorization is not None
                err = make_training_error(
                    TrainingErrorCode.SANDBOX_FAILED,
                    sbx_res.error.message
                    if sbx_res.error is not None
                    else "Sandbox failed during final-test evaluation",
                    category=ErrorCategory.EXECUTION,
                    cause=sbx_res.error,
                )
                final_res = FinalTestEvaluationResult(
                    run_id=job.run_id,
                    experiment_id=job.experiment_id,
                    candidate_id=job.candidate_id,
                    selection_record_id=job.final_test_authorization.selection_record_id,
                    authorization_id=job.final_test_authorization.authorization_id,
                    dataset_reference=job.dataset_reference,
                    pipeline_config_hash=(
                        assembled.result.full_config_hash or job.spec.config_hash()
                    ),
                    status=TrainingJobStatus.FIT_FAILED,
                    error=err,
                )
            events = self._collector.build_events(
                job=job, training_result=None, final_test_result=final_res
            )
            return CandidateExecutionEnvelope(
                training_result=None,
                final_test_result=final_res,
                sandbox_result=sbx_res,
                events=events,
            )

        if "training_result" in w_out and isinstance(w_out["training_result"], dict):
            train_res = TrainingResult.model_validate(w_out["training_result"])
        else:
            train_res = self._sandbox_failure_training_result(job, sbx_res)

        a4_fb = self._collector.build_a4_feedback(
            job=job,
            status=train_res.status,
            error=train_res.error,
            poor_reason=train_res.diagnostics.poor_performance_reason,
        )
        events = self._collector.build_events(
            job=job, training_result=train_res, final_test_result=None
        )
        return CandidateExecutionEnvelope(
            training_result=train_res,
            final_test_result=None,
            sandbox_result=sbx_res,
            events=events,
            a4_feedback=a4_fb,
        )

    def train_batch(
        self,
        jobs: Sequence[TrainingJobRequest],
        *,
        dataset_profile: DatasetProfile,
        task_assessment: TaskUnderstandingAssessment,
        dataset_relative_path: str,
        policy: SandboxExecutionPolicy | None = None,
        cancel_event: threading.Event | None = None,
    ) -> BatchTrainingSummary:
        """Execute a sequence of candidate jobs, preserving completed results on failure."""
        envelopes: list[CandidateExecutionEnvelope] = []
        completed: list[TrainingResult] = []
        failed: list[TrainingResult] = []

        for job in jobs:
            env = self.execute_job(
                job,
                dataset_profile=dataset_profile,
                task_assessment=task_assessment,
                dataset_relative_path=dataset_relative_path,
                policy=policy,
                cancel_event=cancel_event,
            )
            envelopes.append(env)
            if env.training_result is not None:
                if env.training_result.status in {
                    TrainingJobStatus.SUCCEEDED,
                    TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE,
                }:
                    completed.append(env.training_result)
                else:
                    failed.append(env.training_result)

        return BatchTrainingSummary(
            envelopes=tuple(envelopes),
            completed_results=tuple(completed),
            failed_results=tuple(failed),
        )
