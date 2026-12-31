"""E1.1 Versioned SQLite relational schema, forward migrations, and integrity checks."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from agentic_automl.contracts import ErrorCategory, utc_now
from agentic_automl.memory.errors import MemoryError, MemoryErrorCode, make_memory_error
from agentic_automl.memory.schemas import IntegrityCheckReport


@dataclass(frozen=True)
class Migration:
    """Forward-only SQLite schema migration step."""

    version: int
    name: str
    sql: str


MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        version=1,
        name="initial_e1_experiment_history",
        sql="""
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS dataset_availability (
            dataset_id TEXT NOT NULL,
            dataset_version TEXT NOT NULL,
            is_available INTEGER NOT NULL CHECK (is_available IN (0, 1)),
            unavailable_reason TEXT,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (dataset_id, dataset_version)
        );

        CREATE TABLE IF NOT EXISTS experiment_runs (
            run_id TEXT PRIMARY KEY,
            correlation_id TEXT NOT NULL,
            request_id TEXT NOT NULL,
            task_type TEXT NOT NULL,
            objective_sanitized TEXT NOT NULL,
            primary_metric TEXT,
            validation_protocol TEXT,
            lifecycle_status TEXT NOT NULL,
            dataset_id TEXT NOT NULL,
            dataset_version TEXT NOT NULL,
            fingerprint_sha256 TEXT NOT NULL,
            dataset_descriptor_json TEXT NOT NULL,
            dataset_reference_available INTEGER NOT NULL DEFAULT 1 CHECK (
                dataset_reference_available IN (0, 1)
            ),
            privacy_scope TEXT NOT NULL DEFAULT 'private' CHECK (
                privacy_scope IN ('private', 'shared_sanitized')
            ),
            owner_user_id TEXT NOT NULL DEFAULT 'default_user',
            project_id TEXT NOT NULL DEFAULT 'default_project',
            d4_sanitized INTEGER NOT NULL DEFAULT 0 CHECK (d4_sanitized IN (0, 1)),
            d4_sharing_permitted INTEGER NOT NULL DEFAULT 0 CHECK (
                d4_sharing_permitted IN (0, 1)
            ),
            privacy_decision_id TEXT,
            selected_candidate_id TEXT,
            selected_experiment_id TEXT,
            started_at TEXT NOT NULL,
            finished_at TEXT,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS experiment_plans (
            plan_id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL REFERENCES experiment_runs(run_id) ON DELETE CASCADE,
            plan_version INTEGER NOT NULL CHECK (plan_version >= 1),
            parent_plan_id TEXT REFERENCES experiment_plans(plan_id),
            model_family TEXT NOT NULL,
            estimator_id TEXT NOT NULL,
            preprocessing_steps_json TEXT NOT NULL,
            feature_selector_id TEXT,
            primary_metric TEXT NOT NULL,
            validation_protocol TEXT NOT NULL,
            generation_source TEXT NOT NULL,
            rationale TEXT NOT NULL,
            plan_snapshot_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS experiment_configs (
            config_id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL REFERENCES experiment_runs(run_id) ON DELETE CASCADE,
            config_kind TEXT NOT NULL,
            config_hash TEXT,
            random_seed INTEGER,
            environment_versions_json TEXT NOT NULL,
            service_versions_json TEXT NOT NULL,
            budget_snapshot_json TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            recorded_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS experiment_trials (
            trial_record_id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL REFERENCES experiment_runs(run_id) ON DELETE CASCADE,
            experiment_id TEXT NOT NULL,
            candidate_id TEXT NOT NULL,
            plan_id TEXT REFERENCES experiment_plans(plan_id),
            config_id TEXT REFERENCES experiment_configs(config_id),
            trial_number INTEGER,
            is_baseline INTEGER NOT NULL DEFAULT 0 CHECK (is_baseline IN (0, 1)),
            estimator_id TEXT NOT NULL,
            model_family TEXT,
            hyperparameters_json TEXT NOT NULL,
            preprocessing_steps_json TEXT NOT NULL,
            pipeline_spec_version TEXT,
            pipeline_config_hash TEXT,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS experiment_metrics (
            metric_id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL REFERENCES experiment_runs(run_id) ON DELETE CASCADE,
            trial_id TEXT REFERENCES experiment_trials(trial_record_id) ON DELETE CASCADE,
            experiment_id TEXT,
            candidate_id TEXT,
            config_id TEXT REFERENCES experiment_configs(config_id),
            dataset_id TEXT NOT NULL,
            dataset_version TEXT NOT NULL,
            metric_name TEXT NOT NULL,
            metric_value REAL NOT NULL,
            direction TEXT NOT NULL CHECK (direction IN ('maximize', 'minimize')),
            evaluation_stage TEXT NOT NULL CHECK (
                evaluation_stage IN ('training', 'validation', 'cross_validation', 'final_test')
            ),
            split_identity TEXT NOT NULL CHECK (length(trim(split_identity)) > 0),
            evaluation_protocol TEXT NOT NULL CHECK (length(trim(evaluation_protocol)) > 0),
            quality_flag TEXT NOT NULL,
            is_primary INTEGER NOT NULL DEFAULT 1 CHECK (is_primary IN (0, 1)),
            estimator_id TEXT,
            pipeline_config_hash TEXT,
            recorded_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS experiment_failures (
            failure_id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL REFERENCES experiment_runs(run_id) ON DELETE CASCADE,
            trial_id TEXT REFERENCES experiment_trials(trial_record_id) ON DELETE CASCADE,
            candidate_id TEXT,
            failure_category TEXT NOT NULL,
            error_code TEXT,
            estimator_id TEXT,
            diagnostic_summary TEXT NOT NULL,
            recoverable INTEGER NOT NULL DEFAULT 0 CHECK (recoverable IN (0, 1)),
            recorded_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS experiment_resources (
            resource_id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL REFERENCES experiment_runs(run_id) ON DELETE CASCADE,
            trial_id TEXT REFERENCES experiment_trials(trial_record_id) ON DELETE CASCADE,
            candidate_id TEXT,
            duration_seconds REAL,
            duration_unit TEXT,
            cpu_seconds REAL,
            peak_memory_mb REAL,
            memory_unit TEXT,
            llm_calls INTEGER,
            llm_tokens INTEGER,
            measurement_context TEXT NOT NULL,
            recorded_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS experiment_events (
            event_id TEXT PRIMARY KEY,
            idempotency_key TEXT NOT NULL UNIQUE,
            run_id TEXT NOT NULL REFERENCES experiment_runs(run_id) ON DELETE CASCADE,
            correlation_id TEXT NOT NULL,
            event_type TEXT NOT NULL,
            category TEXT NOT NULL,
            producer TEXT NOT NULL,
            candidate_id TEXT,
            plan_id TEXT,
            experiment_id TEXT,
            payload_json TEXT NOT NULL,
            occurred_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS experiment_artifacts (
            artifact_id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL REFERENCES experiment_runs(run_id) ON DELETE CASCADE,
            experiment_id TEXT,
            candidate_id TEXT,
            kind TEXT NOT NULL,
            logical_name TEXT NOT NULL,
            artifact_version TEXT NOT NULL,
            logical_locator TEXT,
            checksum_sha256 TEXT,
            availability_state TEXT NOT NULL,
            extra_metadata_json TEXT NOT NULL,
            recorded_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS experience_influence_traces (
            trace_id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL REFERENCES experiment_runs(run_id) ON DELETE CASCADE,
            plan_id TEXT,
            candidate_id TEXT,
            experience_id TEXT NOT NULL,
            source_experiment_ids_json TEXT NOT NULL,
            target_component TEXT NOT NULL,
            decision TEXT NOT NULL,
            influence_level TEXT NOT NULL,
            reason TEXT NOT NULL,
            ablation_memory_disabled INTEGER NOT NULL DEFAULT 0 CHECK (
                ablation_memory_disabled IN (0, 1)
            ),
            recorded_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_runs_status ON experiment_runs(lifecycle_status);
        CREATE INDEX IF NOT EXISTS idx_runs_task ON experiment_runs(task_type);
        CREATE INDEX IF NOT EXISTS idx_runs_dataset ON experiment_runs(dataset_id, dataset_version);
        CREATE INDEX IF NOT EXISTS idx_plans_run ON experiment_plans(run_id);
        CREATE INDEX IF NOT EXISTS idx_trials_run ON experiment_trials(run_id);
        CREATE INDEX IF NOT EXISTS idx_metrics_run_stage
            ON experiment_metrics(run_id, evaluation_stage);
        CREATE INDEX IF NOT EXISTS idx_failures_run_cat
            ON experiment_failures(run_id, failure_category);
        CREATE INDEX IF NOT EXISTS idx_events_run ON experiment_events(run_id);
        CREATE INDEX IF NOT EXISTS idx_artifacts_run ON experiment_artifacts(run_id);
        CREATE INDEX IF NOT EXISTS idx_influence_run ON experience_influence_traces(run_id);
        """,
    ),
)


def get_current_schema_version(conn: sqlite3.Connection) -> int:
    """Return the highest applied SQLite schema migration version (0 if empty)."""
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
    ).fetchone()
    if row is None:
        return 0
    ver_row = conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations").fetchone()
    return int(ver_row[0]) if ver_row is not None else 0


def apply_migrations(
    conn: sqlite3.Connection,
    migrations: tuple[Migration, ...] = MIGRATIONS,
) -> tuple[int, ...]:
    """Apply pending forward migrations transactionally and return applied version numbers."""
    conn.execute("PRAGMA foreign_keys = ON;")
    current = get_current_schema_version(conn)
    applied: list[int] = []
    for mig in sorted(migrations, key=lambda m: m.version):
        if mig.version <= current:
            continue
        try:
            # executescript issues implicit COMMIT; execute statements inside an explicit
            # transaction instead so rollback restores prior state on partial migration failure.
            statements = [s.strip() for s in mig.sql.split(";") if s.strip()]
            if not conn.in_transaction:
                conn.execute("BEGIN;")
            for stmt in statements:
                conn.execute(stmt)
            conn.execute(
                "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                (mig.version, mig.name, utc_now().isoformat()),
            )
            conn.commit()
            applied.append(mig.version)
            current = mig.version
        except sqlite3.Error as exc:
            if conn.in_transaction:
                conn.rollback()
            raise MemoryError(
                make_memory_error(
                    MemoryErrorCode.MIGRATION_FAILED,
                    f"Failed applying SQLite migration v{mig.version} ({mig.name})",
                    category=ErrorCategory.PERSISTENCE,
                    details={"version": mig.version, "error_type": type(exc).__name__},
                )
            ) from exc
    return tuple(applied)


def run_integrity_check(conn: sqlite3.Connection) -> IntegrityCheckReport:
    """Execute SQLite integrity_check and foreign_key_check pragmas."""
    conn.execute("PRAGMA foreign_keys = ON;")
    integrity_rows = conn.execute("PRAGMA integrity_check;").fetchall()
    integrity_ok = len(integrity_rows) == 1 and str(integrity_rows[0][0]).lower() == "ok"
    fk_rows = conn.execute("PRAGMA foreign_key_check;").fetchall()
    details: list[str] = []
    if not integrity_ok:
        details.extend(str(r[0]) for r in integrity_rows)
    if fk_rows:
        details.append(f"Detected {len(fk_rows)} foreign key violation(s)")
    return IntegrityCheckReport(
        passed=integrity_ok and len(fk_rows) == 0,
        schema_version=get_current_schema_version(conn),
        sqlite_integrity_ok=integrity_ok,
        foreign_key_violations=len(fk_rows),
        details=tuple(details),
    )
