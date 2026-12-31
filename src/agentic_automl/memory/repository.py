"""E1.1–E1.4 & ST1.4 SQLite Experiment History Repository, Recovery & Query APIs."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
import uuid
from collections.abc import Callable, Iterator, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from agentic_automl.config import ManagedWorkspace, WorkspaceArea
from agentic_automl.contracts import (
    ArtifactReference,
    ErrorCategory,
    RunEvent,
    utc_now,
)
from agentic_automl.data import (
    DatasetProfile,
    DeletionAckResult,
    ExternalAckStatus,
    RunLifecycleProvider,
    RunLivenessState,
)
from agentic_automl.hpo import HPOSummaryResult, TrialOutcomeStatus
from agentic_automl.memory.errors import MemoryError, MemoryErrorCode, make_memory_error
from agentic_automl.memory.migrations import apply_migrations, run_integrity_check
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
from agentic_automl.privacy import PrivacyAssessment
from agentic_automl.reporting import RenderedReportOutput
from agentic_automl.storage import StorageError, validate_managed_path, verify_file_integrity
from agentic_automl.training import (
    FinalTestEvaluationResult,
    SplitStrategyKind,
    TrainingJobStatus,
    TrainingResult,
)

if TYPE_CHECKING:
    from agentic_automl.agents.orchestration_schemas import WorkflowRunRecord
    from agentic_automl.agents.plan_schemas import ExperimentPlan

T = TypeVar("T")

_TERMINAL_STATUSES = frozenset(
    {"COMPLETED", "COMPLETED_WITH_WARNINGS", "FAILED", "CANCELLED", "TIMED_OUT"}
)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _eval_stage_from_split(strategy: SplitStrategyKind) -> EvaluationStage:
    if strategy in {SplitStrategyKind.KFOLD, SplitStrategyKind.STRATIFIED_KFOLD}:
        return EvaluationStage.CROSS_VALIDATION
    return EvaluationStage.VALIDATION


def _map_training_failure_category(
    status: TrainingJobStatus, error_code: str | None
) -> FailureCategory:
    if status == TrainingJobStatus.CANCELLED:
        return FailureCategory.CANCELLED
    if status in {TrainingJobStatus.TIMEOUT, TrainingJobStatus.RESOURCE_EXHAUSTED}:
        return FailureCategory.RESOURCE
    if status == TrainingJobStatus.INVALID_CONFIG:
        return FailureCategory.PREPROCESSING
    if status == TrainingJobStatus.INCOMPATIBLE_INPUT:
        return FailureCategory.DATA_COMPATIBILITY
    if status == TrainingJobStatus.METRIC_FAILED:
        return FailureCategory.EVALUATION
    if status == TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE:
        return FailureCategory.PERFORMANCE
    if error_code and error_code.startswith("P4."):
        return FailureCategory.SECURITY_VALIDATION
    return FailureCategory.EXECUTION


class ExperimentRepository:
    """Authoritative E1 SQLite repository for durable, privacy-safe experiment history."""

    def __init__(
        self,
        workspace: ManagedWorkspace,
        settings: MemorySettings | None = None,
    ) -> None:
        self._workspace = workspace
        self._settings = settings if settings is not None else MemorySettings()
        self._workspace.ensure_area(WorkspaceArea.EXPERIMENTS)
        try:
            self._db_path: Path = validate_managed_path(
                self._workspace,
                self._settings.db_filename,
                area=WorkspaceArea.EXPERIMENTS,
                must_exist=False,
                reject_boundary_root=True,
            )
        except StorageError as exc:
            raise MemoryError(
                make_memory_error(
                    MemoryErrorCode.PERSISTENCE_FAILED,
                    "Configured E1 SQLite path failed workspace confinement validation",
                    category=ErrorCategory.PERSISTENCE,
                    cause=exc.error_info,
                )
            ) from exc

        self._lock = threading.RLock()
        self._tx_local = threading.local()
        self._closed = False
        self._initialize_schema()

    @property
    def db_path(self) -> Path:
        return self._db_path

    @property
    def settings(self) -> MemorySettings:
        return self._settings

    def _connect(self) -> sqlite3.Connection:
        if self._closed:
            raise MemoryError(
                make_memory_error(
                    MemoryErrorCode.PERSISTENCE_FAILED,
                    "ExperimentRepository has already been closed",
                    category=ErrorCategory.PERSISTENCE,
                )
            )
        try:
            conn = sqlite3.connect(
                str(self._db_path),
                timeout=max(0.1, self._settings.sqlite_busy_timeout_ms / 1000.0),
                isolation_level=None,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute(f"PRAGMA busy_timeout = {self._settings.sqlite_busy_timeout_ms};")
            conn.execute("PRAGMA journal_mode = WAL;")
            return conn
        except sqlite3.Error as exc:
            raise MemoryError(
                make_memory_error(
                    MemoryErrorCode.PERSISTENCE_FAILED,
                    "Failed to open E1 SQLite repository connection",
                    category=ErrorCategory.PERSISTENCE,
                    details={"error_type": type(exc).__name__},
                )
            ) from exc

    def _initialize_schema(self) -> None:
        with contextlib.closing(self._connect()) as conn:
            apply_migrations(conn)

    def close(self) -> None:
        """Mark repository closed (short-lived connections are already closed per call)."""
        self._closed = True

    def __enter__(self) -> ExperimentRepository:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @contextlib.contextmanager
    def _use_connection(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        active: sqlite3.Connection | None = getattr(self._tx_local, "conn", None)
        if active is not None:
            yield active
            return
        with contextlib.closing(self._connect()) as conn:
            if write:
                try:
                    conn.execute("BEGIN;")
                    yield conn
                    conn.commit()
                except MemoryError:
                    if conn.in_transaction:
                        conn.rollback()
                    raise
                except sqlite3.IntegrityError as exc:
                    if conn.in_transaction:
                        conn.rollback()
                    raise MemoryError(
                        make_memory_error(
                            MemoryErrorCode.INTEGRITY_FAILED,
                            f"SQLite relational integrity constraint failed: {type(exc).__name__}",
                            category=ErrorCategory.VALIDATION,
                        )
                    ) from exc
                except sqlite3.Error as exc:
                    if conn.in_transaction:
                        conn.rollback()
                    raise MemoryError(
                        make_memory_error(
                            MemoryErrorCode.PERSISTENCE_FAILED,
                            f"SQLite persistence failed: {type(exc).__name__}",
                            category=ErrorCategory.PERSISTENCE,
                        )
                    ) from exc
            else:
                yield conn

    def record_transaction(self, fn: Callable[[ExperimentRepository], T]) -> T:
        """Execute multiple E1 writes atomically with rollback on failure."""
        with self._lock:
            existing: sqlite3.Connection | None = getattr(self._tx_local, "conn", None)
            if existing is not None:
                return fn(self)
            with contextlib.closing(self._connect()) as conn:
                self._tx_local.conn = conn
                try:
                    conn.execute("BEGIN;")
                    result = fn(self)
                    conn.commit()
                    return result
                except MemoryError:
                    if conn.in_transaction:
                        conn.rollback()
                    raise
                except sqlite3.IntegrityError as exc:
                    if conn.in_transaction:
                        conn.rollback()
                    raise MemoryError(
                        make_memory_error(
                            MemoryErrorCode.INTEGRITY_FAILED,
                            f"SQLite relational integrity constraint failed: {type(exc).__name__}",
                            category=ErrorCategory.VALIDATION,
                        )
                    ) from exc
                except sqlite3.Error as exc:
                    if conn.in_transaction:
                        conn.rollback()
                    raise MemoryError(
                        make_memory_error(
                            MemoryErrorCode.PERSISTENCE_FAILED,
                            f"SQLite transaction failed: {type(exc).__name__}",
                            category=ErrorCategory.PERSISTENCE,
                        )
                    ) from exc
                except Exception as exc:
                    if conn.in_transaction:
                        conn.rollback()
                    raise MemoryError(
                        make_memory_error(
                            MemoryErrorCode.PERSISTENCE_FAILED,
                            f"Experiment transaction aborted: {type(exc).__name__}",
                            category=ErrorCategory.PERSISTENCE,
                        )
                    ) from exc
                finally:
                    self._tx_local.conn = None

    # ------------------------------------------------------------------
    # Privacy & availability helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_row_accessible(row: sqlite3.Row, access: MemoryAccessContext) -> bool:
        scope = str(row["privacy_scope"])
        owner = str(row["owner_user_id"])
        project = str(row["project_id"])
        if scope == MemoryPrivacyScope.PRIVATE.value:
            return owner == access.user_id and project == access.project_id
        if scope == MemoryPrivacyScope.SHARED_SANITIZED.value:
            if owner == access.user_id and project == access.project_id:
                return True
            if not access.allow_shared:
                return False
            if int(row["d4_sanitized"]) != 1 or int(row["d4_sharing_permitted"]) != 1:
                return False
            return (
                owner in access.permitted_shared_users
                or project in access.permitted_shared_projects
            )
        return False

    def is_dataset_version_available(self, dataset_id: str, version_id: str) -> bool:
        """Return whether E1 considers a specific dataset version available (default True)."""
        with self._use_connection(write=False) as conn:
            row = conn.execute(
                """
                SELECT is_available FROM dataset_availability
                WHERE dataset_id = ? AND dataset_version = ?
                """,
                (dataset_id, version_id),
            ).fetchone()
            if row is None:
                return True
            return int(row["is_available"]) == 1

    # ------------------------------------------------------------------
    # Write primitives (E1.1–E1.3)
    # ------------------------------------------------------------------

    def create_run(self, record: ExperimentRunRecord) -> ExperimentRunRecord:
        """Insert a new ExperimentRunRecord, preserving dataset availability status."""
        with self._lock, self._use_connection(write=True) as conn:
            avail_row = conn.execute(
                """
                SELECT is_available FROM dataset_availability
                WHERE dataset_id = ? AND dataset_version = ?
                """,
                (
                    record.dataset_descriptor.dataset_id,
                    record.dataset_descriptor.dataset_version,
                ),
            ).fetchone()
            effective_avail = (
                (int(avail_row["is_available"]) == 1)
                if avail_row is not None
                else record.dataset_reference_available
            )
            eff_record = record.model_copy(
                update={"dataset_reference_available": effective_avail}
            )
            conn.execute(
                """
                INSERT INTO experiment_runs (
                    run_id, correlation_id, request_id, task_type, objective_sanitized,
                    primary_metric, validation_protocol, lifecycle_status,
                    dataset_id, dataset_version, fingerprint_sha256, dataset_descriptor_json,
                    dataset_reference_available, privacy_scope, owner_user_id, project_id,
                    d4_sanitized, d4_sharing_permitted, privacy_decision_id,
                    selected_candidate_id, selected_experiment_id,
                    started_at, finished_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eff_record.run_id,
                    eff_record.correlation_id,
                    eff_record.request_id,
                    eff_record.task_type,
                    eff_record.objective_sanitized,
                    eff_record.primary_metric,
                    eff_record.validation_protocol,
                    eff_record.lifecycle_status,
                    eff_record.dataset_descriptor.dataset_id,
                    eff_record.dataset_descriptor.dataset_version,
                    eff_record.dataset_descriptor.fingerprint_sha256,
                    eff_record.dataset_descriptor.model_dump_json(),
                    1 if eff_record.dataset_reference_available else 0,
                    eff_record.privacy_scope.value,
                    eff_record.owner_user_id,
                    eff_record.project_id,
                    1 if eff_record.d4_sanitized else 0,
                    1 if eff_record.d4_sharing_permitted else 0,
                    eff_record.privacy_decision_id,
                    eff_record.selected_candidate_id,
                    eff_record.selected_experiment_id,
                    eff_record.started_at.isoformat(),
                    eff_record.finished_at.isoformat() if eff_record.finished_at else None,
                    eff_record.updated_at.isoformat(),
                ),
            )
            return eff_record

    def update_run_status(
        self,
        run_id: str,
        *,
        lifecycle_status: str,
        selected_candidate_id: str | None = None,
        selected_experiment_id: str | None = None,
        finished_at: datetime | None = None,
    ) -> None:
        """Update A1-authoritative lifecycle status on an existing run record."""
        if lifecycle_status not in VALID_A1_RUN_STATES:
            raise MemoryError(
                make_memory_error(
                    MemoryErrorCode.INVALID_LIFECYCLE_STATUS,
                    f"Invalid A1 lifecycle_status '{lifecycle_status}'",
                    category=ErrorCategory.VALIDATION,
                    run_id=run_id,
                )
            )
        now = utc_now().isoformat()
        with self._lock, self._use_connection(write=True) as conn:
            cur = conn.execute(
                """
                UPDATE experiment_runs
                SET lifecycle_status = ?,
                    selected_candidate_id = COALESCE(?, selected_candidate_id),
                    selected_experiment_id = COALESCE(?, selected_experiment_id),
                    finished_at = COALESCE(?, finished_at),
                    updated_at = ?
                WHERE run_id = ?
                """,
                (
                    lifecycle_status,
                    selected_candidate_id,
                    selected_experiment_id,
                    finished_at.isoformat() if finished_at is not None else None,
                    now,
                    run_id,
                ),
            )
            if cur.rowcount == 0:
                raise MemoryError(
                    make_memory_error(
                        MemoryErrorCode.NOT_FOUND,
                        f"Experiment run '{run_id}' was not found",
                        category=ErrorCategory.VALIDATION,
                        run_id=run_id,
                    )
                )

    def record_plan(self, record: ExperimentPlanRecord) -> ExperimentPlanRecord:
        with self._lock, self._use_connection(write=True) as conn:
            conn.execute(
                """
                INSERT INTO experiment_plans (
                    plan_id, run_id, plan_version, parent_plan_id, model_family,
                    estimator_id, preprocessing_steps_json, feature_selector_id,
                    primary_metric, validation_protocol, generation_source, rationale,
                    plan_snapshot_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.plan_id,
                    record.run_id,
                    record.plan_version,
                    record.parent_plan_id,
                    record.model_family,
                    record.estimator_id,
                    json.dumps(list(record.preprocessing_steps)),
                    record.feature_selector_id,
                    record.primary_metric,
                    record.validation_protocol,
                    record.generation_source,
                    record.rationale,
                    json.dumps(record.plan_snapshot, sort_keys=True),
                    record.created_at.isoformat(),
                ),
            )
            return record

    def record_config(self, record: ExperimentConfigRecord) -> ExperimentConfigRecord:
        with self._lock, self._use_connection(write=True) as conn:
            conn.execute(
                """
                INSERT INTO experiment_configs (
                    config_id, run_id, config_kind, config_hash, random_seed,
                    environment_versions_json, service_versions_json,
                    budget_snapshot_json, payload_json, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.config_id,
                    record.run_id,
                    record.config_kind,
                    record.config_hash,
                    record.random_seed,
                    json.dumps(record.environment_versions, sort_keys=True),
                    json.dumps(record.service_versions, sort_keys=True),
                    json.dumps(record.budget_snapshot, sort_keys=True),
                    json.dumps(record.payload, sort_keys=True),
                    record.recorded_at.isoformat(),
                ),
            )
            return record

    def record_trial(self, record: ExperimentTrialRecord) -> ExperimentTrialRecord:
        with self._lock, self._use_connection(write=True) as conn:
            conn.execute(
                """
                INSERT INTO experiment_trials (
                    trial_record_id, run_id, experiment_id, candidate_id, plan_id,
                    config_id, trial_number, is_baseline, estimator_id, model_family,
                    hyperparameters_json, preprocessing_steps_json,
                    pipeline_spec_version, pipeline_config_hash, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.trial_record_id,
                    record.run_id,
                    record.experiment_id,
                    record.candidate_id,
                    record.plan_id,
                    record.config_id,
                    record.trial_number,
                    1 if record.is_baseline else 0,
                    record.estimator_id,
                    record.model_family,
                    json.dumps(record.hyperparameters, sort_keys=True),
                    json.dumps(list(record.preprocessing_steps)),
                    record.pipeline_spec_version,
                    record.pipeline_config_hash,
                    record.status,
                    record.created_at.isoformat(),
                ),
            )
            return record

    def record_metric(self, record: ExperimentMetricRecord) -> ExperimentMetricRecord:
        with self._lock, self._use_connection(write=True) as conn:
            conn.execute(
                """
                INSERT INTO experiment_metrics (
                    metric_id, run_id, trial_id, experiment_id, candidate_id, config_id,
                    dataset_id, dataset_version, metric_name, metric_value, direction,
                    evaluation_stage, split_identity, evaluation_protocol, quality_flag,
                    is_primary, estimator_id, pipeline_config_hash, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.metric_id,
                    record.run_id,
                    record.trial_id,
                    record.experiment_id,
                    record.candidate_id,
                    record.config_id,
                    record.dataset_id,
                    record.dataset_version,
                    record.metric_name,
                    record.metric_value,
                    record.direction,
                    record.evaluation_stage.value,
                    record.split_identity,
                    record.evaluation_protocol,
                    record.quality_flag.value,
                    1 if record.is_primary else 0,
                    record.estimator_id,
                    record.pipeline_config_hash,
                    record.recorded_at.isoformat(),
                ),
            )
            return record

    def record_failure(self, record: ExperimentFailureRecord) -> ExperimentFailureRecord:
        with self._lock, self._use_connection(write=True) as conn:
            conn.execute(
                """
                INSERT INTO experiment_failures (
                    failure_id, run_id, trial_id, candidate_id, failure_category,
                    error_code, estimator_id, diagnostic_summary, recoverable, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.failure_id,
                    record.run_id,
                    record.trial_id,
                    record.candidate_id,
                    record.failure_category.value,
                    record.error_code,
                    record.estimator_id,
                    record.diagnostic_summary,
                    1 if record.recoverable else 0,
                    record.recorded_at.isoformat(),
                ),
            )
            return record

    def record_resource_usage(
        self, record: MeasuredResourceRecord
    ) -> MeasuredResourceRecord:
        with self._lock, self._use_connection(write=True) as conn:
            conn.execute(
                """
                INSERT INTO experiment_resources (
                    resource_id, run_id, trial_id, candidate_id,
                    duration_seconds, duration_unit, cpu_seconds,
                    peak_memory_mb, memory_unit, llm_calls, llm_tokens,
                    measurement_context, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.resource_id,
                    record.run_id,
                    record.trial_id,
                    record.candidate_id,
                    record.duration_seconds,
                    record.duration_unit,
                    record.cpu_seconds,
                    record.peak_memory_mb,
                    record.memory_unit,
                    record.llm_calls,
                    record.llm_tokens,
                    record.measurement_context,
                    record.recorded_at.isoformat(),
                ),
            )
            return record

    def record_event(self, record: ExperimentEventRecord) -> tuple[ExperimentEventRecord, bool]:
        """Persist an event idempotently by ``idempotency_key``. Returns (record, inserted)."""
        with self._lock, self._use_connection(write=True) as conn:
            existing = conn.execute(
                """
                SELECT * FROM experiment_events WHERE idempotency_key = ?
                """,
                (record.idempotency_key,),
            ).fetchone()
            if existing is not None:
                return self._row_to_event(existing), False
            conn.execute(
                """
                INSERT INTO experiment_events (
                    event_id, idempotency_key, run_id, correlation_id, event_type,
                    category, producer, candidate_id, plan_id, experiment_id,
                    payload_json, occurred_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.event_id,
                    record.idempotency_key,
                    record.run_id,
                    record.correlation_id,
                    record.event_type,
                    record.category,
                    record.producer,
                    record.candidate_id,
                    record.plan_id,
                    record.experiment_id,
                    json.dumps(record.payload, sort_keys=True),
                    record.occurred_at.isoformat(),
                ),
            )
            return record, True

    def record_run_event(
        self,
        event: RunEvent,
        *,
        idempotency_key: str,
    ) -> tuple[ExperimentEventRecord, bool]:
        """Persist an F3 RunEvent idempotently."""
        rec = ExperimentEventRecord(
            event_id=_new_id("evt"),
            idempotency_key=idempotency_key,
            run_id=event.run_id,
            correlation_id=event.correlation_id,
            event_type=event.event_type,
            category=event.category.value,
            producer=event.producer,
            candidate_id=event.candidate_id,
            plan_id=event.plan_id,
            experiment_id=event.experiment_id,
            payload=dict(event.payload),
            occurred_at=event.occurred_at,
        )
        return self.record_event(rec)

    def record_artifact_reference(
        self, record: ExperimentArtifactRecord
    ) -> ExperimentArtifactRecord:
        with self._lock, self._use_connection(write=True) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO experiment_artifacts (
                    artifact_id, run_id, experiment_id, candidate_id, kind,
                    logical_name, artifact_version, logical_locator, checksum_sha256,
                    availability_state, extra_metadata_json, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.artifact_id,
                    record.run_id,
                    record.experiment_id,
                    record.candidate_id,
                    record.kind.value,
                    record.logical_name,
                    record.artifact_version,
                    record.logical_locator,
                    record.checksum_sha256,
                    record.availability_state.value,
                    json.dumps(record.extra_metadata, sort_keys=True),
                    record.recorded_at.isoformat(),
                ),
            )
            return record

    def update_artifact_availability(
        self,
        artifact_id: str,
        state: ArtifactAvailabilityState,
    ) -> None:
        with self._lock, self._use_connection(write=True) as conn:
            cur = conn.execute(
                """
                UPDATE experiment_artifacts SET availability_state = ? WHERE artifact_id = ?
                """,
                (state.value, artifact_id),
            )
            if cur.rowcount == 0:
                raise MemoryError(
                    make_memory_error(
                        MemoryErrorCode.NOT_FOUND,
                        f"Artifact reference '{artifact_id}' was not found",
                        category=ErrorCategory.VALIDATION,
                    )
                )

    def record_influence_trace(
        self, record: ExperienceInfluenceRecord
    ) -> ExperienceInfluenceRecord:
        with self._lock, self._use_connection(write=True) as conn:
            conn.execute(
                """
                INSERT INTO experience_influence_traces (
                    trace_id, run_id, plan_id, candidate_id, experience_id,
                    source_experiment_ids_json, target_component, decision,
                    influence_level, reason, ablation_memory_disabled, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.trace_id,
                    record.run_id,
                    record.plan_id,
                    record.candidate_id,
                    record.experience_id,
                    json.dumps(list(record.source_experiment_ids)),
                    record.target_component,
                    record.decision.value,
                    record.influence_level,
                    record.reason,
                    1 if record.ablation_memory_disabled else 0,
                    record.recorded_at.isoformat(),
                ),
            )
            return record

    # ------------------------------------------------------------------
    # High-level Workflow Persistence
    # ------------------------------------------------------------------

    def persist_workflow_run(
        self,
        *,
        run_record: WorkflowRunRecord,
        dataset_profile: DatasetProfile,
        task_type: str,
        objective_sanitized: str,
        plans: Sequence[ExperimentPlan] = (),
        training_results: Sequence[TrainingResult] = (),
        hpo_summaries: Sequence[HPOSummaryResult] = (),
        final_test_result: FinalTestEvaluationResult | None = None,
        report: RenderedReportOutput | None = None,
        privacy_assessment: PrivacyAssessment | None = None,
        access_context: MemoryAccessContext | None = None,
        privacy_scope: MemoryPrivacyScope = MemoryPrivacyScope.PRIVATE,
        d4_sharing_permitted: bool = False,
        influence_traces: Sequence[ExperienceInfluenceRecord] = (),
        extra_artifacts: Sequence[ArtifactReference] = (),
    ) -> ExperimentRunRecord:
        """Atomically persist a completed or partial AutoML run without losing partial results."""
        ctx = access_context if access_context is not None else MemoryAccessContext()
        descriptor = SafeDatasetDescriptor.from_dataset_profile(dataset_profile)

        sel = run_record.selection_record
        primary_metric = None
        val_proto = None
        if plans:
            primary_metric = plans[0].evaluation.primary_metric
            val_proto = plans[0].evaluation.validation_protocol
        elif training_results:
            for tr in training_results:
                if tr.metric_identity is not None:
                    primary_metric = tr.metric_identity.metric_name
                    val_proto = tr.metric_identity.validation_protocol.value
                    break

        env_versions: dict[str, str] = {}
        for tr in training_results:
            if tr.environment_versions:
                env_versions = dict(tr.environment_versions)
                break

        d4_sanitized = (
            privacy_assessment.llm_context_release_authorized
            if privacy_assessment is not None
            else False
        )
        priv_decision_id = (
            privacy_assessment.decision_id if privacy_assessment is not None else None
        )

        def _tx(repo: ExperimentRepository) -> ExperimentRunRecord:
            run_entry = repo.create_run(
                ExperimentRunRecord(
                    run_id=run_record.run_id,
                    correlation_id=run_record.correlation_id,
                    request_id=run_record.request_id,
                    task_type=task_type,
                    objective_sanitized=objective_sanitized,
                    primary_metric=primary_metric,
                    validation_protocol=val_proto,
                    lifecycle_status=run_record.state.value,
                    dataset_descriptor=descriptor,
                    privacy_scope=privacy_scope,
                    owner_user_id=ctx.user_id,
                    project_id=ctx.project_id,
                    d4_sanitized=d4_sanitized,
                    d4_sharing_permitted=d4_sharing_permitted and d4_sanitized,
                    privacy_decision_id=priv_decision_id,
                    selected_candidate_id=(sel.selected_candidate_id if sel else None),
                    selected_experiment_id=(sel.selected_experiment_id if sel else None),
                    started_at=run_record.started_at,
                    finished_at=run_record.finished_at,
                    updated_at=utc_now(),
                )
            )

            cfg_rec = repo.record_config(
                ExperimentConfigRecord(
                    config_id=_new_id("cfg"),
                    run_id=run_record.run_id,
                    config_kind="workflow_run_config",
                    random_seed=run_record.snapshot.context.random_seed,
                    environment_versions=env_versions,
                    service_versions={"e1_schema": "1"},
                    budget_snapshot=run_record.budget_policy.model_dump(mode="json"),
                    payload={
                        "budget_consumption": run_record.budget_consumption.model_dump(
                            mode="json"
                        ),
                    },
                )
            )

            repo.record_resource_usage(
                MeasuredResourceRecord(
                    resource_id=_new_id("res"),
                    run_id=run_record.run_id,
                    llm_calls=run_record.budget_consumption.llm_calls_used,
                    llm_tokens=run_record.budget_consumption.llm_tokens_used,
                    measurement_context="a1_budget_consumption",
                )
            )

            plan_by_id: dict[str, ExperimentPlan] = {}
            plan_by_est: dict[str, ExperimentPlan] = {}
            all_plan_ids = {p.plan_id for p in plans}
            sorted_plans = sorted(plans, key=lambda p: (p.plan_version, p.plan_id))
            for plan in sorted_plans:
                plan_by_id[plan.plan_id] = plan
                plan_by_est[plan.model.estimator.component_id] = plan
                prep_steps = tuple(
                    s.component_id for s in plan.preprocessing.numerical_steps
                ) + tuple(s.component_id for s in plan.preprocessing.categorical_steps)
                fs_id = (
                    plan.feature_processing.feature_selection.component_id
                    if plan.feature_processing.feature_selection is not None
                    else None
                )
                eff_parent_id = (
                    plan.parent_plan_id if plan.parent_plan_id in all_plan_ids else None
                )
                repo.record_plan(
                    ExperimentPlanRecord(
                        plan_id=plan.plan_id,
                        run_id=run_record.run_id,
                        plan_version=plan.plan_version,
                        parent_plan_id=eff_parent_id,
                        model_family=plan.model.model_family,
                        estimator_id=plan.model.estimator.component_id,
                        preprocessing_steps=prep_steps,
                        feature_selector_id=fs_id,
                        primary_metric=plan.evaluation.primary_metric,
                        validation_protocol=plan.evaluation.validation_protocol,
                        generation_source=plan.provenance.generation_source,
                        rationale=plan.rationale,
                        plan_snapshot=plan.model_dump(mode="json"),
                    )
                )

            cand_to_plan: dict[str, str] = {
                c.candidate_id: c.plan_id for c in run_record.candidates
            }

            def _persist_training(tr: TrainingResult) -> None:
                linked_plan_id = cand_to_plan.get(tr.candidate_id)
                linked_plan = (
                    plan_by_id.get(linked_plan_id)
                    if linked_plan_id
                    else plan_by_est.get(tr.estimator_id)
                )
                trial_rec_id = _new_id("trl")
                prep_steps = (
                    tuple(s.component_id for s in linked_plan.preprocessing.numerical_steps)
                    + tuple(s.component_id for s in linked_plan.preprocessing.categorical_steps)
                    if linked_plan is not None
                    else ()
                )
                repo.record_trial(
                    ExperimentTrialRecord(
                        trial_record_id=trial_rec_id,
                        run_id=run_record.run_id,
                        experiment_id=tr.experiment_id,
                        candidate_id=tr.candidate_id,
                        plan_id=linked_plan.plan_id if linked_plan is not None else None,
                        config_id=cfg_rec.config_id,
                        trial_number=tr.trial_id,
                        is_baseline=tr.is_baseline,
                        estimator_id=tr.estimator_id,
                        model_family=(
                            linked_plan.model.model_family if linked_plan is not None else None
                        ),
                        hyperparameters=dict(tr.estimator_params),
                        preprocessing_steps=prep_steps,
                        pipeline_spec_version=tr.pipeline_spec_version,
                        pipeline_config_hash=tr.pipeline_config_hash,
                        status=tr.status.value,
                    )
                )

                repo.record_resource_usage(
                    MeasuredResourceRecord(
                        resource_id=_new_id("res"),
                        run_id=run_record.run_id,
                        trial_id=trial_rec_id,
                        candidate_id=tr.candidate_id,
                        duration_seconds=tr.duration_seconds,
                        measurement_context="m1_training_execution",
                    )
                )

                if tr.metric_identity is not None:
                    proto = tr.metric_identity.validation_protocol.value
                    split_id = tr.metric_identity.split_id
                    direction = tr.metric_identity.direction.value
                    val_stage = _eval_stage_from_split(tr.metric_identity.validation_protocol)
                    q_flag = (
                        MetricQualityFlag.POOR_PERFORMANCE
                        if tr.diagnostics.poor_performance
                        else (
                            MetricQualityFlag.INVALID_PREDICTIONS
                            if tr.diagnostics.invalid_prediction_detected
                            else MetricQualityFlag.VALID
                        )
                    )
                    if (
                        tr.train_metrics is not None
                        and tr.train_metrics.primary_score is not None
                    ):
                        repo.record_metric(
                            ExperimentMetricRecord(
                                metric_id=_new_id("met"),
                                run_id=run_record.run_id,
                                trial_id=trial_rec_id,
                                experiment_id=tr.experiment_id,
                                candidate_id=tr.candidate_id,
                                config_id=cfg_rec.config_id,
                                dataset_id=tr.dataset_reference.dataset_id,
                                dataset_version=tr.dataset_reference.dataset_version,
                                metric_name=tr.train_metrics.primary_metric_name,
                                metric_value=tr.train_metrics.primary_score,
                                direction=direction,
                                evaluation_stage=EvaluationStage.TRAINING,
                                split_identity=split_id,
                                evaluation_protocol=proto,
                                quality_flag=q_flag,
                                is_primary=True,
                                estimator_id=tr.estimator_id,
                                pipeline_config_hash=tr.pipeline_config_hash,
                            )
                        )
                    if (
                        tr.validation_metrics is not None
                        and tr.validation_metrics.primary_score is not None
                    ):
                        repo.record_metric(
                            ExperimentMetricRecord(
                                metric_id=_new_id("met"),
                                run_id=run_record.run_id,
                                trial_id=trial_rec_id,
                                experiment_id=tr.experiment_id,
                                candidate_id=tr.candidate_id,
                                config_id=cfg_rec.config_id,
                                dataset_id=tr.dataset_reference.dataset_id,
                                dataset_version=tr.dataset_reference.dataset_version,
                                metric_name=tr.validation_metrics.primary_metric_name,
                                metric_value=tr.validation_metrics.primary_score,
                                direction=direction,
                                evaluation_stage=val_stage,
                                split_identity=split_id,
                                evaluation_protocol=proto,
                                quality_flag=q_flag,
                                is_primary=True,
                                estimator_id=tr.estimator_id,
                                pipeline_config_hash=tr.pipeline_config_hash,
                            )
                        )

                if tr.status not in {TrainingJobStatus.SUCCEEDED}:
                    err_msg = (
                        tr.error.message
                        if tr.error is not None
                        else (
                            tr.diagnostics.poor_performance_reason
                            or f"Training ended with status {tr.status.value}"
                        )
                    )
                    err_code = tr.error.code if tr.error is not None else None
                    repo.record_failure(
                        ExperimentFailureRecord(
                            failure_id=_new_id("fail"),
                            run_id=run_record.run_id,
                            trial_id=trial_rec_id,
                            candidate_id=tr.candidate_id,
                            failure_category=_map_training_failure_category(tr.status, err_code),
                            error_code=err_code,
                            estimator_id=tr.estimator_id,
                            diagnostic_summary=err_msg[:512],
                            recoverable=bool(tr.error.retryable) if tr.error else False,
                        )
                    )

                for art_ref in tr.artifact_references:
                    repo.record_artifact_reference(
                        ExperimentArtifactRecord.from_f3_reference(
                            art_ref, run_id=run_record.run_id
                        )
                    )

            seen_trial_keys: set[tuple[str, int | None, str]] = set()
            for tr in training_results:
                key = (tr.candidate_id, tr.trial_id, tr.pipeline_config_hash)
                if key not in seen_trial_keys:
                    seen_trial_keys.add(key)
                    _persist_training(tr)

            for hpo in hpo_summaries:
                for trial in hpo.trials:
                    if trial.training_result is not None:
                        t_res = trial.training_result
                        key = (t_res.candidate_id, t_res.trial_id, t_res.pipeline_config_hash)
                        if key not in seen_trial_keys:
                            seen_trial_keys.add(key)
                            _persist_training(t_res)
                    elif trial.status != TrialOutcomeStatus.COMPLETED:
                        repo.record_failure(
                            ExperimentFailureRecord(
                                failure_id=_new_id("fail"),
                                run_id=run_record.run_id,
                                candidate_id=trial.trial_candidate_id,
                                failure_category=FailureCategory.OPTIMISATION,
                                error_code=(trial.error.code if trial.error else None),
                                estimator_id=hpo.estimator_id,
                                diagnostic_summary=(
                                    trial.error.message[:512]
                                    if trial.error is not None
                                    else (
                                        f"HPO trial {trial.trial_number} "
                                        f"status={trial.status.value}"
                                    )
                                ),
                                recoverable=False,
                            )
                        )

            effective_final = final_test_result or (
                sel.final_test_result if sel is not None else None
            )
            if (
                effective_final is not None
                and effective_final.metric_identity is not None
                and effective_final.test_metrics is not None
                and effective_final.test_metrics.primary_score is not None
            ):
                repo.record_metric(
                    ExperimentMetricRecord(
                        metric_id=_new_id("met"),
                        run_id=run_record.run_id,
                        experiment_id=effective_final.experiment_id,
                        candidate_id=effective_final.candidate_id,
                        config_id=cfg_rec.config_id,
                        dataset_id=effective_final.dataset_reference.dataset_id,
                        dataset_version=effective_final.dataset_reference.dataset_version,
                        metric_name=effective_final.test_metrics.primary_metric_name,
                        metric_value=effective_final.test_metrics.primary_score,
                        direction=effective_final.metric_identity.direction.value,
                        evaluation_stage=EvaluationStage.FINAL_TEST,
                        split_identity=effective_final.metric_identity.split_id,
                        evaluation_protocol=effective_final.metric_identity.validation_protocol.value,
                        quality_flag=MetricQualityFlag.VALID,
                        is_primary=True,
                        pipeline_config_hash=effective_final.pipeline_config_hash,
                    )
                )

            if report is not None:
                for ref in (report.html_artifact_ref, report.json_artifact_ref):
                    if ref is not None:
                        repo.record_artifact_reference(
                            ExperimentArtifactRecord.from_f3_reference(
                                ref, run_id=run_record.run_id
                            )
                        )
            for ref in extra_artifacts:
                repo.record_artifact_reference(
                    ExperimentArtifactRecord.from_f3_reference(ref, run_id=run_record.run_id)
                )

            for idx, ev in enumerate(run_record.events):
                repo.record_run_event(
                    ev,
                    idempotency_key=f"{run_record.run_id}:{idx}:{ev.event_type}",
                )

            for trace in influence_traces:
                repo.record_influence_trace(trace)

            return run_entry

        return self.record_transaction(_tx)

    # ------------------------------------------------------------------
    # Row Hydration & Query APIs for E2 & S1 (E1.4)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_run(row: sqlite3.Row) -> ExperimentRunRecord:
        return ExperimentRunRecord(
            run_id=row["run_id"],
            correlation_id=row["correlation_id"],
            request_id=row["request_id"],
            task_type=row["task_type"],
            objective_sanitized=row["objective_sanitized"],
            primary_metric=row["primary_metric"],
            validation_protocol=row["validation_protocol"],
            lifecycle_status=row["lifecycle_status"],
            dataset_descriptor=SafeDatasetDescriptor.model_validate_json(
                row["dataset_descriptor_json"]
            ),
            dataset_reference_available=bool(row["dataset_reference_available"]),
            privacy_scope=MemoryPrivacyScope(row["privacy_scope"]),
            owner_user_id=row["owner_user_id"],
            project_id=row["project_id"],
            d4_sanitized=bool(row["d4_sanitized"]),
            d4_sharing_permitted=bool(row["d4_sharing_permitted"]),
            privacy_decision_id=row["privacy_decision_id"],
            selected_candidate_id=row["selected_candidate_id"],
            selected_experiment_id=row["selected_experiment_id"],
            started_at=datetime.fromisoformat(row["started_at"]),
            finished_at=(
                datetime.fromisoformat(row["finished_at"]) if row["finished_at"] else None
            ),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    @staticmethod
    def _row_to_plan(row: sqlite3.Row) -> ExperimentPlanRecord:
        return ExperimentPlanRecord(
            plan_id=row["plan_id"],
            run_id=row["run_id"],
            plan_version=int(row["plan_version"]),
            parent_plan_id=row["parent_plan_id"],
            model_family=row["model_family"],
            estimator_id=row["estimator_id"],
            preprocessing_steps=tuple(json.loads(row["preprocessing_steps_json"])),
            feature_selector_id=row["feature_selector_id"],
            primary_metric=row["primary_metric"],
            validation_protocol=row["validation_protocol"],
            generation_source=row["generation_source"],
            rationale=row["rationale"],
            plan_snapshot=json.loads(row["plan_snapshot_json"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    @staticmethod
    def _row_to_trial(row: sqlite3.Row) -> ExperimentTrialRecord:
        return ExperimentTrialRecord(
            trial_record_id=row["trial_record_id"],
            run_id=row["run_id"],
            experiment_id=row["experiment_id"],
            candidate_id=row["candidate_id"],
            plan_id=row["plan_id"],
            config_id=row["config_id"],
            trial_number=row["trial_number"],
            is_baseline=bool(row["is_baseline"]),
            estimator_id=row["estimator_id"],
            model_family=row["model_family"],
            hyperparameters=json.loads(row["hyperparameters_json"]),
            preprocessing_steps=tuple(json.loads(row["preprocessing_steps_json"])),
            pipeline_spec_version=row["pipeline_spec_version"],
            pipeline_config_hash=row["pipeline_config_hash"],
            status=row["status"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    @staticmethod
    def _row_to_metric(row: sqlite3.Row) -> ExperimentMetricRecord:
        return ExperimentMetricRecord(
            metric_id=row["metric_id"],
            run_id=row["run_id"],
            trial_id=row["trial_id"],
            experiment_id=row["experiment_id"],
            candidate_id=row["candidate_id"],
            config_id=row["config_id"],
            dataset_id=row["dataset_id"],
            dataset_version=row["dataset_version"],
            metric_name=row["metric_name"],
            metric_value=float(row["metric_value"]),
            direction=row["direction"],
            evaluation_stage=EvaluationStage(row["evaluation_stage"]),
            split_identity=row["split_identity"],
            evaluation_protocol=row["evaluation_protocol"],
            quality_flag=MetricQualityFlag(row["quality_flag"]),
            is_primary=bool(row["is_primary"]),
            estimator_id=row["estimator_id"],
            pipeline_config_hash=row["pipeline_config_hash"],
            recorded_at=datetime.fromisoformat(row["recorded_at"]),
        )

    @staticmethod
    def _row_to_failure(row: sqlite3.Row) -> ExperimentFailureRecord:
        return ExperimentFailureRecord(
            failure_id=row["failure_id"],
            run_id=row["run_id"],
            trial_id=row["trial_id"],
            candidate_id=row["candidate_id"],
            failure_category=FailureCategory(row["failure_category"]),
            error_code=row["error_code"],
            estimator_id=row["estimator_id"],
            diagnostic_summary=row["diagnostic_summary"],
            recoverable=bool(row["recoverable"]),
            recorded_at=datetime.fromisoformat(row["recorded_at"]),
        )

    @staticmethod
    def _row_to_resource(row: sqlite3.Row) -> MeasuredResourceRecord:
        return MeasuredResourceRecord(
            resource_id=row["resource_id"],
            run_id=row["run_id"],
            trial_id=row["trial_id"],
            candidate_id=row["candidate_id"],
            duration_seconds=row["duration_seconds"],
            duration_unit=row["duration_unit"],
            cpu_seconds=row["cpu_seconds"],
            peak_memory_mb=row["peak_memory_mb"],
            memory_unit=row["memory_unit"],
            llm_calls=row["llm_calls"],
            llm_tokens=row["llm_tokens"],
            measurement_context=row["measurement_context"],
            recorded_at=datetime.fromisoformat(row["recorded_at"]),
        )

    @staticmethod
    def _row_to_config(row: sqlite3.Row) -> ExperimentConfigRecord:
        return ExperimentConfigRecord(
            config_id=row["config_id"],
            run_id=row["run_id"],
            config_kind=row["config_kind"],
            config_hash=row["config_hash"],
            random_seed=row["random_seed"],
            environment_versions=json.loads(row["environment_versions_json"]),
            service_versions=json.loads(row["service_versions_json"]),
            budget_snapshot=json.loads(row["budget_snapshot_json"]),
            payload=json.loads(row["payload_json"]),
            recorded_at=datetime.fromisoformat(row["recorded_at"]),
        )

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> ExperimentEventRecord:
        return ExperimentEventRecord(
            event_id=row["event_id"],
            idempotency_key=row["idempotency_key"],
            run_id=row["run_id"],
            correlation_id=row["correlation_id"],
            event_type=row["event_type"],
            category=row["category"],
            producer=row["producer"],
            candidate_id=row["candidate_id"],
            plan_id=row["plan_id"],
            experiment_id=row["experiment_id"],
            payload=json.loads(row["payload_json"]),
            occurred_at=datetime.fromisoformat(row["occurred_at"]),
        )

    @staticmethod
    def _row_to_artifact(row: sqlite3.Row) -> ExperimentArtifactRecord:
        return ExperimentArtifactRecord(
            artifact_id=row["artifact_id"],
            run_id=row["run_id"],
            experiment_id=row["experiment_id"],
            candidate_id=row["candidate_id"],
            kind=row["kind"],
            logical_name=row["logical_name"],
            artifact_version=row["artifact_version"],
            logical_locator=row["logical_locator"],
            checksum_sha256=row["checksum_sha256"],
            availability_state=ArtifactAvailabilityState(row["availability_state"]),
            extra_metadata=json.loads(row["extra_metadata_json"]),
            recorded_at=datetime.fromisoformat(row["recorded_at"]),
        )

    @staticmethod
    def _row_to_influence(row: sqlite3.Row) -> ExperienceInfluenceRecord:
        return ExperienceInfluenceRecord(
            trace_id=row["trace_id"],
            run_id=row["run_id"],
            plan_id=row["plan_id"],
            candidate_id=row["candidate_id"],
            experience_id=row["experience_id"],
            source_experiment_ids=tuple(json.loads(row["source_experiment_ids_json"])),
            target_component=row["target_component"],
            decision=row["decision"],
            influence_level=row["influence_level"],
            reason=row["reason"],
            ablation_memory_disabled=bool(row["ablation_memory_disabled"]),
            recorded_at=datetime.fromisoformat(row["recorded_at"]),
        )

    def get_run(
        self,
        run_id: str,
        *,
        access_context: MemoryAccessContext | None = None,
    ) -> ExperimentRunRecord:
        ctx = access_context if access_context is not None else MemoryAccessContext()
        with self._use_connection(write=False) as conn:
            row = conn.execute(
                "SELECT * FROM experiment_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if row is None:
                raise MemoryError(
                    make_memory_error(
                        MemoryErrorCode.NOT_FOUND,
                        f"Experiment run '{run_id}' was not found",
                        category=ErrorCategory.VALIDATION,
                        run_id=run_id,
                    )
                )
            if not self._is_row_accessible(row, ctx):
                raise MemoryError(
                    make_memory_error(
                        MemoryErrorCode.PRIVACY_VIOLATION,
                        f"Access denied to experiment run '{run_id}' under privacy policy",
                        category=ErrorCategory.PRIVACY,
                        run_id=run_id,
                    )
                )
            return self._row_to_run(row)

    def list_runs(
        self,
        *,
        access_context: MemoryAccessContext | None = None,
        status: str | None = None,
        task_type: str | None = None,
        dataset_id: str | None = None,
        dataset_version: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> PagedRunsResult:
        """Query bounded, privacy-filtered experiment runs for S1 & E2."""
        ctx = access_context if access_context is not None else MemoryAccessContext()
        eff_limit = min(
            max(1, limit if limit is not None else self._settings.default_query_limit),
            500,
        )
        eff_offset = max(0, offset)
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("lifecycle_status = ?")
            params.append(status)
        if task_type is not None:
            clauses.append("task_type = ?")
            params.append(task_type)
        if dataset_id is not None:
            clauses.append("dataset_id = ?")
            params.append(dataset_id)
        if dataset_version is not None:
            clauses.append("dataset_version = ?")
            params.append(dataset_version)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._use_connection(write=False) as conn:
            rows = conn.execute(
                f"SELECT * FROM experiment_runs {where_sql} ORDER BY started_at DESC, run_id ASC",
                params,
            ).fetchall()
            permitted = [self._row_to_run(r) for r in rows if self._is_row_accessible(r, ctx)]
            total = len(permitted)
            page = permitted[eff_offset : eff_offset + eff_limit]
            return PagedRunsResult(
                runs=tuple(page),
                total_count=total,
                limit=eff_limit,
                offset=eff_offset,
                has_more=(eff_offset + len(page)) < total,
            )

    def query_plans(
        self,
        run_id: str,
        *,
        access_context: MemoryAccessContext | None = None,
    ) -> tuple[ExperimentPlanRecord, ...]:
        self.get_run(run_id, access_context=access_context)
        with self._use_connection(write=False) as conn:
            rows = conn.execute(
                "SELECT * FROM experiment_plans WHERE run_id = ? ORDER BY plan_version ASC",
                (run_id,),
            ).fetchall()
            return tuple(self._row_to_plan(r) for r in rows)

    def query_trials(
        self,
        run_id: str,
        *,
        access_context: MemoryAccessContext | None = None,
    ) -> tuple[ExperimentTrialRecord, ...]:
        self.get_run(run_id, access_context=access_context)
        with self._use_connection(write=False) as conn:
            rows = conn.execute(
                "SELECT * FROM experiment_trials WHERE run_id = ? ORDER BY created_at ASC",
                (run_id,),
            ).fetchall()
            return tuple(self._row_to_trial(r) for r in rows)

    def query_metrics(
        self,
        *,
        run_id: str | None = None,
        dataset_id: str | None = None,
        dataset_version: str | None = None,
        metric_name: str | None = None,
        exclude_final_test: bool = True,
        access_context: MemoryAccessContext | None = None,
        limit: int | None = None,
    ) -> tuple[ExperimentMetricRecord, ...]:
        """Query contextual metrics; excludes FINAL_TEST by default for pre-selection safety."""
        ctx = access_context if access_context is not None else MemoryAccessContext()
        eff_limit = min(
            max(1, limit if limit is not None else self._settings.default_query_limit),
            500,
        )
        clauses: list[str] = []
        params: list[Any] = []
        if run_id is not None:
            self.get_run(run_id, access_context=ctx)
            clauses.append("m.run_id = ?")
            params.append(run_id)
        if dataset_id is not None:
            clauses.append("m.dataset_id = ?")
            params.append(dataset_id)
        if dataset_version is not None:
            clauses.append("m.dataset_version = ?")
            params.append(dataset_version)
        if metric_name is not None:
            clauses.append("m.metric_name = ?")
            params.append(metric_name)
        if exclude_final_test:
            clauses.append("m.evaluation_stage != 'final_test'")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._use_connection(write=False) as conn:
            rows = conn.execute(
                f"""
                SELECT m.*, r.privacy_scope, r.owner_user_id, r.project_id,
                       r.d4_sanitized, r.d4_sharing_permitted
                FROM experiment_metrics m
                JOIN experiment_runs r ON m.run_id = r.run_id
                {where_sql}
                ORDER BY m.recorded_at ASC
                """,
                params,
            ).fetchall()
            out = [self._row_to_metric(r) for r in rows if self._is_row_accessible(r, ctx)]
            return tuple(out[:eff_limit])

    def query_failures(
        self,
        *,
        run_id: str | None = None,
        failure_category: FailureCategory | None = None,
        access_context: MemoryAccessContext | None = None,
        limit: int | None = None,
    ) -> tuple[ExperimentFailureRecord, ...]:
        ctx = access_context if access_context is not None else MemoryAccessContext()
        eff_limit = min(
            max(1, limit if limit is not None else self._settings.default_query_limit),
            500,
        )
        clauses: list[str] = []
        params: list[Any] = []
        if run_id is not None:
            self.get_run(run_id, access_context=ctx)
            clauses.append("f.run_id = ?")
            params.append(run_id)
        if failure_category is not None:
            clauses.append("f.failure_category = ?")
            params.append(failure_category.value)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._use_connection(write=False) as conn:
            rows = conn.execute(
                f"""
                SELECT f.*, r.privacy_scope, r.owner_user_id, r.project_id,
                       r.d4_sanitized, r.d4_sharing_permitted
                FROM experiment_failures f
                JOIN experiment_runs r ON f.run_id = r.run_id
                {where_sql}
                ORDER BY f.recorded_at ASC
                """,
                params,
            ).fetchall()
            out = [self._row_to_failure(r) for r in rows if self._is_row_accessible(r, ctx)]
            return tuple(out[:eff_limit])

    def query_resources(
        self,
        run_id: str,
        *,
        access_context: MemoryAccessContext | None = None,
    ) -> tuple[MeasuredResourceRecord, ...]:
        self.get_run(run_id, access_context=access_context)
        with self._use_connection(write=False) as conn:
            rows = conn.execute(
                "SELECT * FROM experiment_resources WHERE run_id = ? ORDER BY recorded_at ASC",
                (run_id,),
            ).fetchall()
            return tuple(self._row_to_resource(r) for r in rows)

    def query_configs(
        self,
        run_id: str,
        *,
        access_context: MemoryAccessContext | None = None,
    ) -> tuple[ExperimentConfigRecord, ...]:
        self.get_run(run_id, access_context=access_context)
        with self._use_connection(write=False) as conn:
            rows = conn.execute(
                "SELECT * FROM experiment_configs WHERE run_id = ? ORDER BY recorded_at ASC",
                (run_id,),
            ).fetchall()
            return tuple(self._row_to_config(r) for r in rows)

    def query_events(
        self,
        run_id: str,
        *,
        access_context: MemoryAccessContext | None = None,
    ) -> tuple[ExperimentEventRecord, ...]:
        self.get_run(run_id, access_context=access_context)
        with self._use_connection(write=False) as conn:
            rows = conn.execute(
                "SELECT * FROM experiment_events WHERE run_id = ? ORDER BY occurred_at ASC",
                (run_id,),
            ).fetchall()
            return tuple(self._row_to_event(r) for r in rows)

    def query_artifacts(
        self,
        run_id: str,
        *,
        access_context: MemoryAccessContext | None = None,
        verify_availability: bool = False,
    ) -> tuple[ExperimentArtifactRecord, ...]:
        self.get_run(run_id, access_context=access_context)
        with self._use_connection(write=False) as conn:
            rows = conn.execute(
                "SELECT * FROM experiment_artifacts WHERE run_id = ? ORDER BY recorded_at ASC",
                (run_id,),
            ).fetchall()
            records = [self._row_to_artifact(r) for r in rows]

        if not verify_availability:
            return tuple(records)

        verified: list[ExperimentArtifactRecord] = []
        for rec in records:
            if rec.logical_locator is None:
                verified.append(rec)
                continue
            try:
                path = validate_managed_path(
                    self._workspace,
                    rec.logical_locator,
                    must_exist=False,
                    reject_boundary_root=True,
                )
            except StorageError:
                verified.append(
                    rec.model_copy(
                        update={"availability_state": ArtifactAvailabilityState.UNAVAILABLE}
                    )
                )
                continue
            if not path.is_file():
                verified.append(
                    rec.model_copy(
                        update={"availability_state": ArtifactAvailabilityState.UNAVAILABLE}
                    )
                )
            elif rec.checksum_sha256 is not None:
                chk = verify_file_integrity(
                    self._workspace,
                    rec.logical_locator,
                    rec.checksum_sha256,
                )
                state = (
                    ArtifactAvailabilityState.AVAILABLE
                    if chk.ok
                    else ArtifactAvailabilityState.VERIFICATION_FAILED
                )
                verified.append(rec.model_copy(update={"availability_state": state}))
            else:
                verified.append(rec)
        return tuple(verified)

    def query_influence_traces(
        self,
        run_id: str,
        *,
        access_context: MemoryAccessContext | None = None,
    ) -> tuple[ExperienceInfluenceRecord, ...]:
        self.get_run(run_id, access_context=access_context)
        with self._use_connection(write=False) as conn:
            rows = conn.execute(
                """
                SELECT * FROM experience_influence_traces
                WHERE run_id = ? ORDER BY recorded_at ASC
                """,
                (run_id,),
            ).fetchall()
            return tuple(self._row_to_influence(r) for r in rows)

    def get_run_lineage(
        self,
        run_id: str,
        *,
        access_context: MemoryAccessContext | None = None,
        include_final_test: bool = False,
        verify_artifacts: bool = False,
    ) -> RunLineageBundle:
        """Fetch full provenance-linked lineage bundle for E2 or S1."""
        run = self.get_run(run_id, access_context=access_context)
        return RunLineageBundle(
            run=run,
            plans=self.query_plans(run_id, access_context=access_context),
            trials=self.query_trials(run_id, access_context=access_context),
            metrics=self.query_metrics(
                run_id=run_id,
                exclude_final_test=not include_final_test,
                access_context=access_context,
                limit=500,
            ),
            failures=self.query_failures(
                run_id=run_id, access_context=access_context, limit=500
            ),
            resources=self.query_resources(run_id, access_context=access_context),
            configs=self.query_configs(run_id, access_context=access_context),
            events=self.query_events(run_id, access_context=access_context),
            artifacts=self.query_artifacts(
                run_id,
                access_context=access_context,
                verify_availability=verify_artifacts,
            ),
            influence_traces=self.query_influence_traces(run_id, access_context=access_context),
        )

    # ------------------------------------------------------------------
    # Recovery, Integrity, & ST1.4 Deletion Acknowledgement
    # ------------------------------------------------------------------

    def verify_integrity(self) -> IntegrityCheckReport:
        with self._use_connection(write=False) as conn:
            return run_integrity_check(conn)

    def reconcile_interrupted_runs(
        self,
        liveness_provider: RunLifecycleProvider,
    ) -> tuple[str, ...]:
        """Reconcile non-terminal E1 runs using authoritative A1 liveness evidence only."""
        updated_ids: list[str] = []
        with self._lock, self._use_connection(write=True) as conn:
            rows = conn.execute(
                "SELECT run_id, lifecycle_status FROM experiment_runs"
            ).fetchall()
            now = utc_now().isoformat()
            for row in rows:
                run_id = str(row["run_id"])
                status = str(row["lifecycle_status"])
                if status in _TERMINAL_STATUSES:
                    continue
                try:
                    live = liveness_provider.get_run_liveness(run_id)
                except Exception:  # noqa: BLE001
                    continue
                new_status: str | None = None
                if live == RunLivenessState.COMPLETED:
                    new_status = "COMPLETED"
                elif live == RunLivenessState.TERMINATED:
                    new_status = "FAILED"
                if new_status is not None and new_status != status:
                    conn.execute(
                        """
                        UPDATE experiment_runs
                        SET lifecycle_status = ?, finished_at = COALESCE(finished_at, ?),
                            updated_at = ?
                        WHERE run_id = ?
                        """,
                        (new_status, now, now, run_id),
                    )
                    updated_ids.append(run_id)
        return tuple(updated_ids)

    def mark_versions_unavailable(
        self,
        dataset_id: str,
        version_ids: tuple[str, ...],
    ) -> DeletionAckResult:
        """ST1.4 D1 HistoryAvailabilityHandler: mark exact versions unavailable, keep history."""
        if not version_ids:
            return DeletionAckResult(
                domain="E1",
                status=ExternalAckStatus.FAILED,
                affected_version_ids=("none",),
                reason="No affected version_ids provided to E1 unavailability update",
            )
        now = utc_now().isoformat()
        try:
            with self._lock, self._use_connection(write=True) as conn:
                for ver_id in version_ids:
                    conn.execute(
                        """
                        INSERT INTO dataset_availability (
                            dataset_id, dataset_version, is_available,
                            unavailable_reason, updated_at
                        ) VALUES (?, ?, 0, 'dataset_version_deleted', ?)
                        ON CONFLICT(dataset_id, dataset_version) DO UPDATE SET
                            is_available = 0,
                            unavailable_reason = excluded.unavailable_reason,
                            updated_at = excluded.updated_at
                        """,
                        (dataset_id, ver_id, now),
                    )
                    conn.execute(
                        """
                        UPDATE experiment_runs
                        SET dataset_reference_available = 0, updated_at = ?
                        WHERE dataset_id = ? AND dataset_version = ?
                        """,
                        (now, dataset_id, ver_id),
                    )
            return DeletionAckResult(
                domain="E1",
                status=ExternalAckStatus.CONFIRMED,
                affected_version_ids=version_ids,
            )
        except Exception as exc:  # noqa: BLE001
            return DeletionAckResult(
                domain="E1",
                status=ExternalAckStatus.FAILED,
                affected_version_ids=version_ids,
                reason=f"E1 unavailability update failed: {type(exc).__name__}",
            )
