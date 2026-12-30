"""P4.2 & P4.3 — Runtime security policy, ML integrity checks, and output sanitization."""

from __future__ import annotations

import re

from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import DatasetReference
from agentic_automl.data import (
    AccuracyLabel,
    DatasetProfile,
    PlanningReadiness,
    ProfilingStatus,
    TaskType,
    TaskUnderstandingAssessment,
)
from agentic_automl.pipelines import PipelineSpecification, PipelineTaskType
from agentic_automl.sandbox.schemas import (
    ArtifactCheckResult,
    PolicyValidationReport,
    SandboxExecutionRequest,
)
from agentic_automl.sandbox.settings import SandboxSettings
from agentic_automl.storage import StorageError, validate_managed_path

_ALLOWED_WORKER_MODES = frozenset({"verify_p3_assembly", "m1_train"})
_TASK_ALIGNMENT = {
    TaskType.BINARY_CLASSIFICATION: PipelineTaskType.BINARY_CLASSIFICATION,
    TaskType.MULTICLASS_CLASSIFICATION: PipelineTaskType.MULTICLASS_CLASSIFICATION,
    TaskType.REGRESSION: PipelineTaskType.REGRESSION,
}
_CLASSIFICATION_METRICS = frozenset(
    {"accuracy", "f1", "f1_macro", "f1_weighted", "roc_auc", "log_loss", "precision", "recall"}
)
_REGRESSION_METRICS = frozenset({"rmse", "mae", "r2", "mse", "mape"})

_FORBIDDEN_ENV_TOKENS = (
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "API_KEY",
    "CREDENTIAL",
    "PRIVATE_KEY",
    "DOCKER_HOST",
    "OLLAMA",
    "PIP_INDEX_URL",
    "PIP_EXTRA_INDEX_URL",
)
_FORBIDDEN_MOUNT_SUBSTRINGS = (
    "docker.sock",
    "/.ssh",
    "/.aws",
    "/.kube",
    "/.gnupg",
    ".env",
    "privacy/mappings",
    "privacy\\mappings",
)

_REDACT_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-+/=]{4,}")
_REDACT_PREFIX_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{10,}|lin_api_[A-Za-z0-9]{10,})"
)
_REDACT_PEM_RE = re.compile(r"-----BEGIN\s+(?:[A-Z ]+\s+)?PRIVATE KEY-----")
_REDACT_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_REDACT_SSN_RE = re.compile(r"(?<![.\d-])\d{3}-\d{2}-\d{4}(?![.\d-])")
_REDACT_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s\"'<>|]+")
_REDACT_POSIX_PATH_RE = re.compile(
    r"/(?:home|Users|etc|var|tmp|root|opt|mnt)/[^\s\"'<>|]+"
)


def validate_ml_integrity(
    spec: PipelineSpecification,
    *,
    dataset_profile: DatasetProfile,
    task_assessment: TaskUnderstandingAssessment,
    request: SandboxExecutionRequest,
) -> tuple[ArtifactCheckResult, ...]:
    """Check detectable ML execution-integrity conditions before sandbox start (P4.3)."""
    checks: list[ArtifactCheckResult] = []
    ctx = request.training_context

    # 1. Authoritative D3 readiness gate.
    ready = (
        task_assessment.is_planning_ready
        and task_assessment.planning_readiness != PlanningReadiness.BLOCKED
    )
    checks.append(
        ArtifactCheckResult(
            check_name="d3_readiness",
            passed=ready,
            severity="info" if ready else "error",
            message=(
                "D3 task understanding authorizes execution"
                if ready
                else "D3 readiness is blocked; execution rejected"
            ),
        )
    )

    # 2. D2 profile evidence sufficiency.
    d2_ok = (
        dataset_profile.status != ProfilingStatus.FAILED
        and dataset_profile.schema_accuracy.label
        not in {AccuracyLabel.UNAVAILABLE, AccuracyLabel.INCOMPLETE}
    )
    checks.append(
        ArtifactCheckResult(
            check_name="d2_profile_evidence",
            passed=d2_ok,
            severity="info" if d2_ok else "error",
            message=(
                "D2 schema profile evidence is sufficient"
                if d2_ok
                else "D2 schema profile is incomplete or failed"
            ),
        )
    )

    # 3. Exact dataset version & target alignment across spec, D2, D3, and training context.
    def _same_ds_identity(a: DatasetReference, b: DatasetReference) -> bool:
        return (
            a.dataset_id == b.dataset_id
            and a.dataset_version == b.dataset_version
            and a.fingerprint_sha256 == b.fingerprint_sha256
        )

    ref_ok = (
        _same_ds_identity(spec.dataset_reference, dataset_profile.dataset_reference)
        and _same_ds_identity(spec.dataset_reference, task_assessment.dataset_reference)
        and ctx.target_column == spec.target_column
        and ctx.target_column == dataset_profile.confirmed_target_column
    )
    checks.append(
        ArtifactCheckResult(
            check_name="dataset_target_alignment",
            passed=ref_ok,
            severity="info" if ref_ok else "error",
            message=(
                "Dataset version and target column match across D2, D3, P1, and M1 context"
                if ref_ok
                else "Dataset version or target column mismatch across execution context"
            ),
        )
    )

    # 4. Target column excluded from feature branches.
    all_features = set(spec.columns.numerical_columns) | set(spec.columns.categorical_columns)
    target_excluded = ctx.target_column not in all_features
    checks.append(
        ArtifactCheckResult(
            check_name="target_excluded_from_features",
            passed=target_excluded,
            severity="info" if target_excluded else "error",
            message=(
                "Target column is excluded from feature preprocessing branches"
                if target_excluded
                else "Target column appears in feature branches (direct leakage)"
            ),
        )
    )

    # 5. Leakage-safe fold fitting & untouched validation/test partitions.
    leak_safe = ctx.fit_preprocessing_inside_folds and not ctx.use_validation_or_test_for_fit
    checks.append(
        ArtifactCheckResult(
            check_name="fold_fitting_boundary",
            passed=leak_safe,
            severity="info" if leak_safe else "error",
            message=(
                "Preprocessing fitting is confined inside training folds"
                if leak_safe
                else "Training context violates fold-only preprocessing or test-set isolation"
            ),
        )
    )

    # 6. Task & metric compatibility.
    d3_task = _TASK_ALIGNMENT.get(task_assessment.task_interpretation.task_type)
    metric = ctx.evaluation_metric.strip().lower()
    if ctx.task_type in {
        PipelineTaskType.BINARY_CLASSIFICATION,
        PipelineTaskType.MULTICLASS_CLASSIFICATION,
    }:
        metric_ok = metric in _CLASSIFICATION_METRICS
    else:
        metric_ok = metric in _REGRESSION_METRICS
    task_metric_ok = d3_task == spec.task_type == ctx.task_type and metric_ok
    checks.append(
        ArtifactCheckResult(
            check_name="task_metric_compatibility",
            passed=task_metric_ok,
            severity="info" if task_metric_ok else "error",
            message=(
                "Task type and evaluation metric are mutually compatible"
                if task_metric_ok
                else "Task type or evaluation metric mismatch in execution context"
            ),
        )
    )

    # 7. Surface D2 leakage indicators as non-proof warnings.
    if dataset_profile.leakage_indicators:
        checks.append(
            ArtifactCheckResult(
                check_name="d2_leakage_warnings",
                passed=True,
                severity="warning",
                message=(
                    f"D2 reported {len(dataset_profile.leakage_indicators)} potential leakage "
                    "indicator(s) (heuristic warning only; not proof of leakage)"
                ),
            )
        )

    return tuple(checks)


def validate_execution_policy(
    request: SandboxExecutionRequest,
    *,
    workspace: ManagedWorkspace,
    settings: SandboxSettings,
) -> PolicyValidationReport:
    """Fail-closed validation of sandbox image, network, privilege, mount, and resource policy."""
    checks: list[ArtifactCheckResult] = []
    failures: list[str] = []
    warnings: list[str] = []
    policy = request.policy

    def _record(name: str, ok: bool, msg: str) -> None:
        checks.append(
            ArtifactCheckResult(
                check_name=name,
                passed=ok,
                severity="info" if ok else "error",
                message=msg,
            )
        )
        if not ok:
            failures.append(msg)

    _record(
        "worker_mode_allowlisted",
        policy.worker_mode in _ALLOWED_WORKER_MODES,
        (
            f"Worker mode '{policy.worker_mode}' is allowlisted"
            if policy.worker_mode in _ALLOWED_WORKER_MODES
            else f"Worker mode '{policy.worker_mode}' is not allowlisted"
        ),
    )

    image_ok = policy.image in settings.approved_image_allowlist
    _record(
        "approved_image",
        image_ok,
        (
            f"Runtime image '{policy.image}' is in approved allowlist"
            if image_ok
            else f"Runtime image '{policy.image}' is not in approved allowlist"
        ),
    )

    _record(
        "network_disabled",
        policy.network_disabled and settings.network_mode == "none",
        (
            "Candidate network access is disabled (network_mode=none)"
            if policy.network_disabled and settings.network_mode == "none"
            else "Candidate network access must remain disabled under MVP policy"
        ),
    )

    _record(
        "no_dynamic_installs",
        not policy.allow_dynamic_installs,
        (
            "Dynamic package installs/downloads are prohibited"
            if not policy.allow_dynamic_installs
            else "Dynamic package installs are strictly prohibited in sandbox"
        ),
    )

    _record(
        "no_host_credentials_or_socket",
        not policy.allow_host_credentials and not policy.allow_docker_socket,
        (
            "Host credentials and Docker socket exposure are disabled"
            if not policy.allow_host_credentials and not policy.allow_docker_socket
            else "Exposing host credentials or Docker socket to sandbox is prohibited"
        ),
    )

    non_root_ok = policy.non_root_user.strip() not in {"", "0", "0:0", "root", "root:root"}
    hardening_ok = (
        non_root_ok
        and policy.read_only_root_fs
        and policy.drop_all_capabilities
        and policy.no_new_privileges
    )
    _record(
        "least_privilege_container",
        hardening_ok,
        (
            "Non-root user, read-only rootfs, cap-drop=ALL, and no-new-privileges enabled"
            if hardening_ok
            else (
                "Container hardening flags (non-root, read-only rootfs, cap-drop, "
                "no-new-privileges) required"
            )
        ),
    )

    limits = policy.limits
    limits_ok = (
        0.0 < limits.cpu_limit <= settings.default_cpu_limit * 4
        and 64 <= limits.memory_mb <= settings.default_memory_mb * 4
        and 16 <= limits.disk_mb <= settings.default_disk_mb * 4
        and 8 <= limits.pids_limit <= settings.default_pids_limit * 4
        and 0.0 < limits.timeout_seconds <= settings.default_timeout_seconds * 4
    )
    _record(
        "resource_limits_bounded",
        limits_ok,
        (
            "Requested CPU, memory, disk, PIDs, and wall-clock limits are bounded"
            if limits_ok
            else "Requested resource limits exceed configured safe upper bounds"
        ),
    )

    # Validate explicit mounts via ST1.1 confinement (no root/credentials/socket/mappings).
    mounts_ok = True
    mount_reasons: list[str] = []
    if request.dataset_relative_path is not None:
        try:
            validate_managed_path(
                workspace, request.dataset_relative_path, reject_boundary_root=True
            )
        except StorageError:
            mounts_ok = False
            mount_reasons.append("dataset_relative_path escapes managed workspace")
        lowered_ds = request.dataset_relative_path.replace("\\", "/").lower()
        if any(tok in lowered_ds for tok in _FORBIDDEN_MOUNT_SUBSTRINGS):
            mounts_ok = False
            mount_reasons.append("dataset_relative_path targets restricted security path")

    for mount in policy.mounts:
        norm_rel = mount.host_relative_path.replace("\\", "/").strip()
        lowered = norm_rel.lower()
        if norm_rel in {".", "", "/"} or norm_rel.startswith("/") or ".." in norm_rel:
            mounts_ok = False
            mount_reasons.append("Mount must be a safe workspace-relative subpath")
            continue
        if any(tok in lowered for tok in _FORBIDDEN_MOUNT_SUBSTRINGS):
            mounts_ok = False
            mount_reasons.append(
                "Mount targets prohibited credential, mapping, or Docker socket path"
            )
            continue
        if not mount.read_only and not lowered.startswith("temp/"):
            mounts_ok = False
            mount_reasons.append("Writable mounts are restricted to per-run temp/ subdirectories")
            continue
        try:
            validate_managed_path(workspace, norm_rel, reject_boundary_root=True)
        except StorageError:
            mounts_ok = False
            mount_reasons.append("Mount host path fails workspace containment check")

    _record(
        "mount_allowlist_safe",
        mounts_ok,
        (
            "Explicit mounts pass least-privilege workspace containment"
            if mounts_ok
            else "; ".join(mount_reasons)
        ),
    )

    # Environment variables must not carry secrets or package-index overrides.
    bad_env = [
        key
        for key in policy.env_vars
        if any(tok in key.upper() for tok in _FORBIDDEN_ENV_TOKENS)
    ]
    _record(
        "env_vars_safe",
        len(bad_env) == 0,
        (
            "Sandbox environment variables contain no prohibited secret/runtime keys"
            if not bad_env
            else f"Prohibited sandbox environment variable(s) rejected ({len(bad_env)})"
        ),
    )

    return PolicyValidationReport(
        allowed=len(failures) == 0,
        checks=tuple(checks),
        failure_reasons=tuple(failures),
        warnings=tuple(warnings),
    )


def sanitize_sandbox_output(raw_text: str, *, max_bytes: int) -> tuple[str, bool]:
    """Redact secrets/PII/host paths and bound byte size of sandbox stdout/stderr."""
    if not raw_text:
        return "", False
    cleaned = _REDACT_BEARER_RE.sub("Bearer [REDACTED]", raw_text)
    cleaned = _REDACT_PREFIX_RE.sub("[REDACTED_TOKEN]", cleaned)
    cleaned = _REDACT_PEM_RE.sub("[REDACTED_PRIVATE_KEY]", cleaned)
    cleaned = _REDACT_EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _REDACT_SSN_RE.sub("[REDACTED_SSN]", cleaned)
    cleaned = _REDACT_WIN_PATH_RE.sub("[REDACTED_PATH]", cleaned)
    cleaned = _REDACT_POSIX_PATH_RE.sub("[REDACTED_PATH]", cleaned)

    encoded = cleaned.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return cleaned, False
    truncated = encoded[:max_bytes].decode("utf-8", errors="ignore") + "\n...[TRUNCATED]"
    return truncated, True
