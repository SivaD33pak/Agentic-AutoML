"""M2.3 & M2.4 — Sequential Optuna TrialCoordinator, budgets, and outcome tracking."""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping
from typing import Any

import optuna

from agentic_automl.contracts import ContractMetadata, ErrorCategory, EventCategory, RunEvent
from agentic_automl.data import DatasetProfile, TaskUnderstandingAssessment
from agentic_automl.hpo.schemas import (
    HPOError,
    HPOErrorCode,
    HPOStudyConfig,
    HPOSummaryResult,
    HPOTrialRecord,
    M2A4FeedbackSignal,
    TrialOutcomeStatus,
    make_hpo_error,
)
from agentic_automl.hpo.search_space import SearchSpaceManager, canonical_params_hash
from agentic_automl.hpo.settings import HPOSettings
from agentic_automl.hpo.study import OptunaStudyManager
from agentic_automl.pipelines import ParameterSearchSpace, PipelineSpecification
from agentic_automl.sandbox import ResourceLimits, SandboxExecutionPolicy
from agentic_automl.training import (
    EvaluationScope,
    MetricDirection,
    TrainingController,
    TrainingJobRequest,
    TrainingJobStatus,
    TrainingResult,
)

_M1_TO_TRIAL_STATUS = {
    TrainingJobStatus.SUCCEEDED: TrialOutcomeStatus.COMPLETED,
    TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE: TrialOutcomeStatus.COMPLETED_POOR_PERFORMANCE,
    TrainingJobStatus.INVALID_CONFIG: TrialOutcomeStatus.INVALID_CONFIG,
    TrainingJobStatus.INCOMPATIBLE_INPUT: TrialOutcomeStatus.INVALID_CONFIG,
    TrainingJobStatus.FIT_FAILED: TrialOutcomeStatus.FAILED,
    TrainingJobStatus.METRIC_FAILED: TrialOutcomeStatus.FAILED,
    TrainingJobStatus.TIMEOUT: TrialOutcomeStatus.TIMED_OUT,
    TrainingJobStatus.RESOURCE_EXHAUSTED: TrialOutcomeStatus.RESOURCE_EXHAUSTED,
    TrainingJobStatus.CANCELLED: TrialOutcomeStatus.CANCELLED,
    TrainingJobStatus.FINAL_TEST_UNAUTHORIZED: TrialOutcomeStatus.FAILED,
}


class OptimizationController:
    """Bounded sequential Optuna HPO coordinator invoking M1 TrainingController per trial."""

    def __init__(
        self,
        training_controller: TrainingController,
        settings: HPOSettings | None = None,
        search_space_manager: SearchSpaceManager | None = None,
        study_manager: OptunaStudyManager | None = None,
    ) -> None:
        self._training = training_controller
        self._settings = settings if settings is not None else HPOSettings()
        self._search_mgr = (
            search_space_manager if search_space_manager is not None else SearchSpaceManager()
        )
        self._study_mgr = study_manager if study_manager is not None else OptunaStudyManager()

    def _effective_limits(self, config: HPOStudyConfig) -> tuple[int, float, float]:
        max_trials = config.budget.max_trials
        total_timeout = config.budget.total_timeout_seconds
        per_trial_timeout = config.budget.per_trial_timeout_seconds
        if config.budget_reference is not None:
            if config.budget_reference.max_trials is not None:
                max_trials = min(max_trials, config.budget_reference.max_trials)
            if config.budget_reference.timeout_seconds is not None:
                total_timeout = min(total_timeout, float(config.budget_reference.timeout_seconds))
                per_trial_timeout = min(per_trial_timeout, total_timeout)
        return max(1, max_trials), total_timeout, min(per_trial_timeout, total_timeout)

    def optimize(
        self,
        config: HPOStudyConfig,
        *,
        dataset_profile: DatasetProfile,
        task_assessment: TaskUnderstandingAssessment,
        dataset_relative_path: str,
        search_space_overrides: Mapping[str, ParameterSearchSpace] | None = None,
        base_policy: SandboxExecutionPolicy | None = None,
        cancel_event: threading.Event | None = None,
    ) -> HPOSummaryResult:
        """Run a bounded sequential Optuna HPO study strictly on development/validation data."""
        if config.evaluation_scope != EvaluationScope.DEVELOPMENT_VALIDATION:
            raise HPOError(
                make_hpo_error(
                    HPOErrorCode.FINAL_TEST_FORBIDDEN,
                    "M2 optimization cannot access final_test scope",
                    category=ErrorCategory.PRIVACY,
                )
            )

        started = time.monotonic()
        search_space = self._search_mgr.derive_search_space(
            config.base_spec,
            dataset_profile=dataset_profile,
            overrides=search_space_overrides,
        )
        n_splits = config.split_config.n_splits or 5
        supports_intermediate = n_splits >= 3
        study, pruning_applied = self._study_mgr.create_study(
            config,
            supports_intermediate_reporting=supports_intermediate,
        )

        max_trials, total_timeout, per_trial_timeout = self._effective_limits(config)
        invalid_hashes: set[str] = set()
        trial_records: list[HPOTrialRecord] = []
        events: list[RunEvent] = []
        budget_exhausted_reason: str | None = None

        best_trial_num: int | None = None
        best_cand_id: str | None = None
        best_obj: float | None = None
        best_params: dict[str, Any] = {}
        best_spec: PipelineSpecification | None = None
        best_train_res: TrainingResult | None = None

        for trial_idx in range(max_trials):
            elapsed = time.monotonic() - started
            remaining = total_timeout - elapsed
            if remaining <= 0.0:
                budget_exhausted_reason = (
                    f"Total HPO time budget ({total_timeout:.2f}s) exhausted after "
                    f"{trial_idx} trial(s)"
                )
                break
            if cancel_event is not None and cancel_event.is_set():
                budget_exhausted_reason = "HPO study cancelled via cancellation signal"
                break

            trial = study.ask()
            trial_start = time.monotonic()
            trial_cand_id = f"{config.base_spec.candidate_id}_t{trial.number:03d}"
            suggested = self._study_mgr.suggest_params(trial, search_space)
            cfg_hash = canonical_params_hash(suggested)

            # Never retry an identical previously rejected invalid configuration.
            if cfg_hash in invalid_hashes:
                err = make_hpo_error(
                    HPOErrorCode.INVALID_TRIAL_CONFIG,
                    "Skipped duplicate invalid hyperparameter configuration",
                    category=ErrorCategory.VALIDATION,
                    details={"trial_number": trial.number},
                )
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
                trial_records.append(
                    HPOTrialRecord(
                        trial_number=trial.number,
                        trial_candidate_id=trial_cand_id,
                        config_hash=cfg_hash,
                        params=suggested,
                        status=TrialOutcomeStatus.INVALID_CONFIG,
                        duration_seconds=max(0.0, time.monotonic() - trial_start),
                        error=err,
                    )
                )
                continue

            trial_spec = self._search_mgr.apply_trial_params(
                config.base_spec,
                suggested,
                trial_candidate_id=trial_cand_id,
            )
            valid_ok, invalid_reasons = self._search_mgr.validate_trial_spec(
                trial_spec,
                dataset_profile=dataset_profile,
                task_assessment=task_assessment,
            )
            if not valid_ok:
                invalid_hashes.add(cfg_hash)
                err = make_hpo_error(
                    HPOErrorCode.INVALID_TRIAL_CONFIG,
                    "; ".join(invalid_reasons)[:1500],
                    category=ErrorCategory.VALIDATION,
                    details={"trial_number": trial.number},
                )
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
                trial_records.append(
                    HPOTrialRecord(
                        trial_number=trial.number,
                        trial_candidate_id=trial_cand_id,
                        config_hash=cfg_hash,
                        params=suggested,
                        status=TrialOutcomeStatus.INVALID_CONFIG,
                        duration_seconds=max(0.0, time.monotonic() - trial_start),
                        error=err,
                    )
                )
                continue

            trial_timeout = min(per_trial_timeout, remaining)
            trial_policy = (
                base_policy.model_copy(
                    update={
                        "worker_mode": "m1_train",
                        "limits": base_policy.limits.model_copy(
                            update={"timeout_seconds": trial_timeout}
                        ),
                    }
                )
                if base_policy is not None
                else SandboxExecutionPolicy(
                    image="agentic-automl-sandbox:latest",
                    worker_mode="m1_train",
                    limits=ResourceLimits(timeout_seconds=trial_timeout),
                )
            )
            job = TrainingJobRequest(
                run_id=config.run_id,
                experiment_id=config.experiment_id,
                candidate_id=trial_cand_id,
                correlation_id=config.correlation_id,
                trial_id=trial.number,
                spec=trial_spec,
                dataset_reference=config.dataset_reference,
                target_column=trial_spec.target_column,
                task_type=trial_spec.task_type,
                primary_metric=config.primary_metric,
                evaluation_scope=EvaluationScope.DEVELOPMENT_VALIDATION,
                split_config=config.split_config,
                random_seed=config.random_seed,
                budget_reference=config.budget_reference,
                baseline_reference_score=config.baseline_reference_score,
            )

            envelope = self._training.execute_job(
                job,
                dataset_profile=dataset_profile,
                task_assessment=task_assessment,
                dataset_relative_path=dataset_relative_path,
                policy=trial_policy,
                cancel_event=cancel_event,
            )
            t_res = envelope.training_result
            if t_res is None:
                err = make_hpo_error(
                    HPOErrorCode.STUDY_FAILED,
                    "M1 returned no TrainingResult for HPO trial",
                    category=ErrorCategory.EXECUTION,
                )
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
                trial_records.append(
                    HPOTrialRecord(
                        trial_number=trial.number,
                        trial_candidate_id=trial_cand_id,
                        config_hash=cfg_hash,
                        params=suggested,
                        status=TrialOutcomeStatus.FAILED,
                        duration_seconds=max(0.0, time.monotonic() - trial_start),
                        error=err,
                    )
                )
                continue

            outcome = _M1_TO_TRIAL_STATUS.get(t_res.status, TrialOutcomeStatus.FAILED)
            if outcome == TrialOutcomeStatus.INVALID_CONFIG:
                invalid_hashes.add(cfg_hash)

            obj_val: float | None = None
            pruned_step: int | None = None
            if outcome in {
                TrialOutcomeStatus.COMPLETED,
                TrialOutcomeStatus.COMPLETED_POOR_PERFORMANCE,
            } and (
                t_res.validation_metrics is not None
                and t_res.validation_metrics.primary_score is not None
            ):
                obj_val = float(t_res.validation_metrics.primary_score)
                # Optional fold-level pruning check when intermediate folds exist and pruner active.
                if pruning_applied and t_res.fold_results:
                    running_scores: list[float] = []
                    for fold in t_res.fold_results:
                        if fold.val_metrics.primary_score is not None:
                            running_scores.append(fold.val_metrics.primary_score)
                            trial.report(
                                sum(running_scores) / len(running_scores),
                                step=fold.fold_index,
                            )
                            if (
                                fold.fold_index < len(t_res.fold_results) - 1
                                and trial.should_prune()
                            ):
                                outcome = TrialOutcomeStatus.PRUNED
                                pruned_step = fold.fold_index
                                break

                if outcome == TrialOutcomeStatus.PRUNED:
                    study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                else:
                    study.tell(trial, obj_val)
                    is_better = best_obj is None or (
                        (config.direction == MetricDirection.MAXIMIZE and obj_val > best_obj)
                        or (config.direction == MetricDirection.MINIMIZE and obj_val < best_obj)
                    )
                    if is_better:
                        best_obj = obj_val
                        best_trial_num = trial.number
                        best_cand_id = trial_cand_id
                        best_params = dict(suggested)
                        best_spec = trial_spec
                        best_train_res = t_res
            else:
                study.tell(trial, state=optuna.trial.TrialState.FAIL)

            trial_records.append(
                HPOTrialRecord(
                    trial_number=trial.number,
                    trial_candidate_id=trial_cand_id,
                    config_hash=cfg_hash,
                    params=suggested,
                    status=outcome,
                    objective_value=obj_val,
                    duration_seconds=max(0.0, time.monotonic() - trial_start),
                    pruned_at_step=pruned_step,
                    training_result=t_res,
                    error=t_res.error,
                )
            )
            events.append(
                RunEvent(
                    metadata=ContractMetadata(schema_name="f3.run_event", producer="M2"),
                    event_type="m2.trial.recorded",
                    category=EventCategory.EXPERIMENT,
                    producer="M2",
                    run_id=config.run_id,
                    correlation_id=config.correlation_id,
                    candidate_id=trial_cand_id,
                    experiment_id=config.experiment_id,
                    payload={
                        "study_name": config.study_name,
                        "trial_number": trial.number,
                        "status": outcome.value,
                    },
                    error=t_res.error,
                )
            )

        counts = {s: 0 for s in TrialOutcomeStatus}
        for rec in trial_records:
            counts[rec.status] += 1

        failed_n = (
            counts[TrialOutcomeStatus.FAILED]
            + counts[TrialOutcomeStatus.TIMED_OUT]
            + counts[TrialOutcomeStatus.RESOURCE_EXHAUSTED]
        )
        invalid_n = counts[TrialOutcomeStatus.INVALID_CONFIG]
        a4_fb: M2A4FeedbackSignal | None = None
        if best_trial_num is None and trial_records:
            a4_fb = M2A4FeedbackSignal(
                run_id=config.run_id,
                base_candidate_id=config.base_spec.candidate_id,
                study_name=config.study_name,
                correctable=(failed_n + invalid_n > 0),
                recommended_action="select_simpler_estimator_or_adjust_budget",
                failed_trial_count=failed_n,
                invalid_trial_count=invalid_n,
                summary="HPO study completed zero valid trials; recommend candidate revision",
            )

        total_dur = max(0.0, time.monotonic() - started)
        return HPOSummaryResult(
            study_name=config.study_name,
            run_id=config.run_id,
            experiment_id=config.experiment_id,
            base_candidate_id=config.base_spec.candidate_id,
            correlation_id=config.correlation_id,
            dataset_reference=config.dataset_reference,
            estimator_id=config.base_spec.estimator.component_id,
            primary_metric=config.primary_metric,
            direction=config.direction,
            sampler=config.sampler,
            pruner_requested=config.pruner,
            pruning_applied=pruning_applied,
            random_seed=config.random_seed,
            search_space=search_space,
            total_trials_run=len(trial_records),
            completed_count=counts[TrialOutcomeStatus.COMPLETED],
            poor_performance_count=counts[TrialOutcomeStatus.COMPLETED_POOR_PERFORMANCE],
            failed_count=counts[TrialOutcomeStatus.FAILED],
            pruned_count=counts[TrialOutcomeStatus.PRUNED],
            timed_out_count=counts[TrialOutcomeStatus.TIMED_OUT],
            invalid_config_count=counts[TrialOutcomeStatus.INVALID_CONFIG],
            resource_exhausted_count=counts[TrialOutcomeStatus.RESOURCE_EXHAUSTED],
            cancelled_count=counts[TrialOutcomeStatus.CANCELLED],
            best_trial_number=best_trial_num,
            best_candidate_id=best_cand_id,
            best_objective_value=best_obj,
            best_params=best_params,
            best_pipeline_spec=best_spec,
            best_training_result=best_train_res,
            trials=tuple(trial_records),
            duration_seconds=total_dur,
            budget_requested=config.budget,
            budget_exhausted_reason=budget_exhausted_reason,
            events=tuple(events),
            a4_feedback=a4_fb,
        )
