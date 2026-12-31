"""P4.3 & P4.4 — Restricted Docker sandbox runtime, monitoring, and cleanup manager."""

from __future__ import annotations

import json
import re
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import ErrorCategory, ErrorInfo, utc_now
from agentic_automl.pipelines import (
    AssembledPipelineArtifact,
    validate_pipeline_specification,
)
from agentic_automl.sandbox.policy import (
    sanitize_sandbox_output,
    validate_execution_policy,
    validate_ml_integrity,
)
from agentic_automl.sandbox.schemas import (
    ArtifactValidationReport,
    CleanupStatus,
    EffectiveResourceLimits,
    ExecutionOutcomeStatus,
    ObservedResourceMetrics,
    SandboxErrorCode,
    SandboxExecutionRequest,
    SandboxExecutionResult,
    make_sandbox_error,
)
from agentic_automl.sandbox.settings import DOCKER_LIMITATIONS_NOTICE, SandboxSettings
from agentic_automl.sandbox.validator import validate_pipeline_artifact
from agentic_automl.storage import (
    StorageError,
    atomic_write_text,
    ensure_directory,
    resolve_safe_path,
    safe_delete_directory,
    validate_managed_path,
)


@dataclass(frozen=True)
class RawContainerRun:
    """Low-level container execution outcome returned by a SandboxRuntimeAdapter."""

    exit_code: int | None
    stdout: str
    stderr: str
    duration_seconds: float
    timed_out: bool = False
    cancelled: bool = False
    oom_killed: bool = False
    infrastructure_error: str | None = None
    effective_limits: EffectiveResourceLimits | None = None
    cleanup_ok: bool = True
    cleanup_error: str | None = None


class SandboxRuntimeAdapter(Protocol):
    """Protocol abstracting Docker container lifecycle for offline tests and live CLI."""

    def check_image_available(self, image: str) -> tuple[bool, str | None]: ...

    def run_container(
        self,
        *,
        container_name: str,
        request: SandboxExecutionRequest,
        input_host_dir: Path,
        output_host_dir: Path,
        dataset_host_file: Path | None,
        cancel_event: threading.Event | None,
    ) -> RawContainerRun: ...

    def cleanup_container(self, container_name: str) -> tuple[bool, str | None]: ...


class DockerCliSandboxAdapter:
    """Docker CLI sandbox runtime enforcing network=none, non-root, read-only rootfs & limits."""

    def __init__(self, settings: SandboxSettings | None = None) -> None:
        self._settings = settings if settings is not None else SandboxSettings()

    def check_image_available(self, image: str) -> tuple[bool, str | None]:
        cmd = [self._settings.docker_binary, "image", "inspect", image]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
        except OSError as exc:
            return False, f"Docker CLI unavailable: {type(exc).__name__}"
        except subprocess.TimeoutExpired:
            return False, "Docker image inspect timed out"
        if proc.returncode != 0:
            return False, f"Approved sandbox image '{image}' is not available locally"
        return True, None

    def build_run_command(
        self,
        *,
        container_name: str,
        request: SandboxExecutionRequest,
        input_host_dir: Path,
        output_host_dir: Path,
        dataset_host_file: Path | None,
    ) -> list[str]:
        """Construct an explicit, shell-free docker run argument vector."""
        policy = request.policy
        limits = policy.limits
        memory_arg = f"{limits.memory_mb}m"
        tmpfs_spec = f"/tmp:rw,noexec,nosuid,size={limits.disk_mb}m"

        cmd: list[str] = [
            self._settings.docker_binary,
            "run",
            "--name",
            container_name,
            "--network=none",
            "--user",
            policy.non_root_user,
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true",
            "--cpus",
            f"{limits.cpu_limit}",
            "--memory",
            memory_arg,
            "--memory-swap",
            memory_arg,
            "--pids-limit",
            str(limits.pids_limit),
            "--tmpfs",
            tmpfs_spec,
            "--mount",
            f"type=bind,src={input_host_dir.resolve()},dst=/sandbox/input,readonly",
            "--mount",
            f"type=bind,src={output_host_dir.resolve()},dst=/sandbox/output",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "PYTHONUNBUFFERED=1",
        ]
        if dataset_host_file is not None:
            cmd.extend(
                [
                    "--mount",
                    f"type=bind,src={dataset_host_file.resolve()},dst=/sandbox/data/dataset.csv,readonly",
                ]
            )
        for key, val in sorted(policy.env_vars.items()):
            cmd.extend(["-e", f"{key}={val}"])

        cmd.extend(
            [
                policy.image,
                "python",
                "-m",
                "agentic_automl.sandbox.worker_entry",
                "--spec",
                "/sandbox/input/spec.json",
                "--profile",
                "/sandbox/input/profile.json",
                "--task",
                "/sandbox/input/task.json",
                "--output",
                "/sandbox/output/worker_result.json",
                "--mode",
                policy.worker_mode,
            ]
        )
        if request.job_config is not None:
            cmd.extend(["--job-config", "/sandbox/input/job_config.json"])
        if dataset_host_file is not None:
            cmd.extend(["--dataset", "/sandbox/data/dataset.csv"])
        return cmd

    def inspect_container(
        self,
        container_name: str,
        request: SandboxExecutionRequest,
    ) -> tuple[EffectiveResourceLimits | None, bool]:
        """Inspect actual applied Docker limits and OOMKilled flag."""
        cmd = [self._settings.docker_binary, "inspect", container_name]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10.0, check=False)
            if proc.returncode != 0 or not proc.stdout.strip():
                return None, False
            info_list = json.loads(proc.stdout)
            if not info_list:
                return None, False
            info = info_list[0]
            host_cfg = info.get("HostConfig", {})
            cfg = info.get("Config", {})
            state = info.get("State", {})

            nano_cpus = int(host_cfg.get("NanoCpus", 0) or 0)
            cpu_effective = (
                nano_cpus / 1_000_000_000.0 if nano_cpus > 0 else request.policy.limits.cpu_limit
            )
            mem_bytes = int(host_cfg.get("Memory", 0) or 0)
            mem_mb_eff = (
                max(1, mem_bytes // (1024 * 1024))
                if mem_bytes > 0
                else request.policy.limits.memory_mb
            )
            pids_eff = int(host_cfg.get("PidsLimit", 0) or request.policy.limits.pids_limit)
            network_mode = str(host_cfg.get("NetworkMode", "")).lower()
            cap_drop = host_cfg.get("CapDrop") or []
            sec_opts = host_cfg.get("SecurityOpt") or []
            effective = EffectiveResourceLimits(
                cpu_limit=cpu_effective,
                memory_mb=mem_mb_eff,
                disk_mb=request.policy.limits.disk_mb,
                pids_limit=pids_eff,
                timeout_seconds=request.policy.limits.timeout_seconds,
                network_disabled=(network_mode == "none"),
                user=str(cfg.get("User") or request.policy.non_root_user),
                read_only_root_fs=bool(host_cfg.get("ReadonlyRootfs", False)),
                capabilities_dropped=("ALL" in cap_drop),
                no_new_privileges=any("no-new-privileges" in str(opt) for opt in sec_opts),
                verified_by_runtime=True,
            )
            return effective, bool(state.get("OOMKilled", False))
        except Exception:
            return None, False

    def cleanup_container(self, container_name: str) -> tuple[bool, str | None]:
        cmd = [self._settings.docker_binary, "rm", "-f", container_name]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self._settings.cleanup_timeout_seconds,
                check=False,
            )
            if proc.returncode == 0 or "No such container" in proc.stderr:
                return True, None
            return False, f"docker rm -f failed with exit code {proc.returncode}"
        except Exception as exc:
            return False, f"docker rm -f failed: {type(exc).__name__}"

    def run_container(
        self,
        *,
        container_name: str,
        request: SandboxExecutionRequest,
        input_host_dir: Path,
        output_host_dir: Path,
        dataset_host_file: Path | None,
        cancel_event: threading.Event | None,
    ) -> RawContainerRun:
        cmd = self.build_run_command(
            container_name=container_name,
            request=request,
            input_host_dir=input_host_dir,
            output_host_dir=output_host_dir,
            dataset_host_file=dataset_host_file,
        )
        started = time.monotonic()
        timed_out = False
        cancelled = False
        stdout = ""
        stderr = ""
        exit_code: int | None = None
        infra_err: str | None = None
        effective_limits: EffectiveResourceLimits | None = None
        oom_killed = False

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except OSError as exc:
            return RawContainerRun(
                exit_code=None,
                stdout="",
                stderr="",
                duration_seconds=max(0.0, time.monotonic() - started),
                infrastructure_error=f"Failed to launch Docker container: {type(exc).__name__}",
                cleanup_ok=True,
            )

        try:
            deadline = started + request.policy.limits.timeout_seconds
            while proc.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    subprocess.run(
                        [self._settings.docker_binary, "kill", container_name],
                        capture_output=True,
                        timeout=5.0,
                        check=False,
                    )
                    proc.terminate()
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    subprocess.run(
                        [self._settings.docker_binary, "kill", container_name],
                        capture_output=True,
                        timeout=5.0,
                        check=False,
                    )
                    proc.terminate()
                    break
                time.sleep(0.05)

            stdout, stderr = proc.communicate(timeout=10.0)
            exit_code = proc.returncode
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate()
            exit_code = proc.returncode
            timed_out = True
        except Exception as exc:
            infra_err = f"Container monitoring failed: {type(exc).__name__}"
        finally:
            effective_limits, oom_killed = self.inspect_container(container_name, request)
            cleanup_ok, cleanup_err = self.cleanup_container(container_name)

        return RawContainerRun(
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            duration_seconds=max(0.0, time.monotonic() - started),
            timed_out=timed_out,
            cancelled=cancelled,
            oom_killed=oom_killed,
            infrastructure_error=infra_err,
            effective_limits=effective_limits,
            cleanup_ok=cleanup_ok,
            cleanup_error=cleanup_err,
        )


def _safe_segment(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-")
    return cleaned or "item"


class SandboxManager:
    """Authoritative P4 validation, controlled execution, monitoring, and cleanup boundary."""

    def __init__(
        self,
        workspace: ManagedWorkspace,
        settings: SandboxSettings | None = None,
        adapter: SandboxRuntimeAdapter | None = None,
    ) -> None:
        self._workspace = workspace
        self._settings = settings if settings is not None else SandboxSettings()
        self._adapter: SandboxRuntimeAdapter = (
            adapter if adapter is not None else DockerCliSandboxAdapter(self._settings)
        )

    @property
    def settings(self) -> SandboxSettings:
        return self._settings

    def execute(
        self,
        request: SandboxExecutionRequest,
        *,
        assembled_artifact: AssembledPipelineArtifact | None = None,
        cancel_event: threading.Event | None = None,
    ) -> SandboxExecutionResult:
        """Validate, execute in restricted Docker sandbox, monitor, and always clean up."""
        started_at = utc_now()

        # 1. Pre-flight ML execution integrity checks (P4.3).
        ml_checks = validate_ml_integrity(
            request.spec,
            dataset_profile=request.dataset_profile,
            task_assessment=request.task_assessment,
            request=request,
        )
        failed_ml = [c for c in ml_checks if not c.passed]
        if failed_ml:
            return SandboxExecutionResult(
                run_id=request.run_id,
                candidate_id=request.candidate_id,
                correlation_id=request.correlation_id,
                status=ExecutionOutcomeStatus.VALIDATION_REJECTED,
                ml_integrity_checks=ml_checks,
                termination_reason="ml_integrity_rejected",
                cleanup_status=CleanupStatus.NOT_NEEDED,
                lease_release_ready=True,
                started_at=started_at,
                finished_at=utc_now(),
                error=make_sandbox_error(
                    SandboxErrorCode.ML_INTEGRITY_FAILED,
                    "; ".join(c.message for c in failed_ml),
                    category=ErrorCategory.VALIDATION,
                ),
            )

        # 2. Pre-flight P4.1 validation (host-side artifact if given, else P1 spec gate).
        val_report: ArtifactValidationReport | None = None
        if assembled_artifact is not None:
            val_report = validate_pipeline_artifact(
                assembled_artifact,
                dataset_profile=request.dataset_profile,
                task_assessment=request.task_assessment,
            )
            if not val_report.valid:
                return SandboxExecutionResult(
                    run_id=request.run_id,
                    candidate_id=request.candidate_id,
                    correlation_id=request.correlation_id,
                    status=ExecutionOutcomeStatus.VALIDATION_REJECTED,
                    validation_report=val_report,
                    ml_integrity_checks=ml_checks,
                    termination_reason="artifact_validation_rejected",
                    cleanup_status=CleanupStatus.NOT_NEEDED,
                    lease_release_ready=True,
                    started_at=started_at,
                    finished_at=utc_now(),
                    error=make_sandbox_error(
                        SandboxErrorCode.VALIDATION_FAILED,
                        "; ".join(val_report.failure_reasons),
                        category=ErrorCategory.VALIDATION,
                    ),
                )
        else:
            spec_val = validate_pipeline_specification(
                request.spec,
                dataset_profile=request.dataset_profile,
                task_assessment=request.task_assessment,
            )
            if not spec_val.valid:
                return SandboxExecutionResult(
                    run_id=request.run_id,
                    candidate_id=request.candidate_id,
                    correlation_id=request.correlation_id,
                    status=ExecutionOutcomeStatus.VALIDATION_REJECTED,
                    ml_integrity_checks=ml_checks,
                    termination_reason="spec_validation_rejected",
                    cleanup_status=CleanupStatus.NOT_NEEDED,
                    lease_release_ready=True,
                    started_at=started_at,
                    finished_at=utc_now(),
                    error=make_sandbox_error(
                        SandboxErrorCode.VALIDATION_FAILED,
                        "; ".join(e.message for e in spec_val.errors),
                        category=ErrorCategory.VALIDATION,
                    ),
                )

        # 3. Fail-closed runtime & security policy validation (P4.2).
        policy_report = validate_execution_policy(
            request,
            workspace=self._workspace,
            settings=self._settings,
        )
        if not policy_report.allowed:
            return SandboxExecutionResult(
                run_id=request.run_id,
                candidate_id=request.candidate_id,
                correlation_id=request.correlation_id,
                status=ExecutionOutcomeStatus.POLICY_REJECTED,
                validation_report=val_report,
                policy_report=policy_report,
                ml_integrity_checks=ml_checks,
                termination_reason="policy_rejected",
                cleanup_status=CleanupStatus.NOT_NEEDED,
                lease_release_ready=True,
                started_at=started_at,
                finished_at=utc_now(),
                error=make_sandbox_error(
                    SandboxErrorCode.POLICY_REJECTED,
                    "; ".join(policy_report.failure_reasons),
                    category=ErrorCategory.PRIVACY,
                ),
            )

        # 4. Cancellation check prior to container creation.
        if cancel_event is not None and cancel_event.is_set():
            return SandboxExecutionResult(
                run_id=request.run_id,
                candidate_id=request.candidate_id,
                correlation_id=request.correlation_id,
                status=ExecutionOutcomeStatus.CANCELLED,
                validation_report=val_report,
                policy_report=policy_report,
                ml_integrity_checks=ml_checks,
                termination_reason="cancelled_before_launch",
                cleanup_status=CleanupStatus.NOT_NEEDED,
                lease_release_ready=True,
                started_at=started_at,
                finished_at=utc_now(),
                error=make_sandbox_error(
                    SandboxErrorCode.CANCELLED,
                    "Sandbox execution cancelled before container launch",
                    category=ErrorCategory.EXECUTION,
                ),
            )

        # 5. Verify approved local image availability (fail closed, NO unsandboxed fallback).
        image_ok, image_err = self._adapter.check_image_available(request.policy.image)
        if not image_ok:
            return SandboxExecutionResult(
                run_id=request.run_id,
                candidate_id=request.candidate_id,
                correlation_id=request.correlation_id,
                status=ExecutionOutcomeStatus.INFRASTRUCTURE_FAILED,
                validation_report=val_report,
                policy_report=policy_report,
                ml_integrity_checks=ml_checks,
                termination_reason="image_unavailable",
                cleanup_status=CleanupStatus.NOT_NEEDED,
                lease_release_ready=True,
                started_at=started_at,
                finished_at=utc_now(),
                error=make_sandbox_error(
                    SandboxErrorCode.IMAGE_UNAVAILABLE,
                    image_err or "Sandbox runtime image unavailable",
                    category=ErrorCategory.PROVIDER,
                    retryable=True,
                ),
            )

        # 6. Stage per-run isolated input/output directories under managed temp/ via ST1.1.
        exec_token = (
            f"{_safe_segment(request.run_id)}_"
            f"{_safe_segment(request.candidate_id)}_{uuid.uuid4().hex[:8]}"
        )
        base_rel = f"temp/sandbox/{exec_token}"
        input_rel = f"{base_rel}/input"
        output_rel = f"{base_rel}/output"

        in_dir_out = ensure_directory(self._workspace, input_rel)
        out_dir_out = ensure_directory(self._workspace, output_rel)
        if not in_dir_out.ok or not out_dir_out.ok:
            return SandboxExecutionResult(
                run_id=request.run_id,
                candidate_id=request.candidate_id,
                correlation_id=request.correlation_id,
                status=ExecutionOutcomeStatus.INFRASTRUCTURE_FAILED,
                validation_report=val_report,
                policy_report=policy_report,
                ml_integrity_checks=ml_checks,
                termination_reason="staging_failed",
                cleanup_status=CleanupStatus.NOT_NEEDED,
                lease_release_ready=True,
                started_at=started_at,
                finished_at=utc_now(),
                error=make_sandbox_error(
                    SandboxErrorCode.SANDBOX_INFRASTRUCTURE_FAILED,
                    "Failed to create per-execution sandbox staging directories",
                    category=ErrorCategory.PERSISTENCE,
                ),
            )

        input_host_dir = resolve_safe_path(self._workspace, input_rel)
        output_host_dir = resolve_safe_path(self._workspace, output_rel)

        dataset_host_file: Path | None = None
        if request.dataset_relative_path is not None:
            try:
                dataset_host_file = validate_managed_path(
                    self._workspace,
                    request.dataset_relative_path,
                    must_exist=True,
                )
            except StorageError:
                safe_delete_directory(self._workspace, base_rel)
                return SandboxExecutionResult(
                    run_id=request.run_id,
                    candidate_id=request.candidate_id,
                    correlation_id=request.correlation_id,
                    status=ExecutionOutcomeStatus.POLICY_REJECTED,
                    validation_report=val_report,
                    policy_report=policy_report,
                    ml_integrity_checks=ml_checks,
                    termination_reason="dataset_path_unavailable",
                    cleanup_status=CleanupStatus.SUCCEEDED,
                    lease_release_ready=True,
                    started_at=started_at,
                    finished_at=utc_now(),
                    error=make_sandbox_error(
                        SandboxErrorCode.POLICY_REJECTED,
                        "Requested dataset version path does not exist inside managed workspace",
                        category=ErrorCategory.VALIDATION,
                    ),
                )

        inputs_to_write: list[tuple[str, str]] = [
            (f"{input_rel}/spec.json", request.spec.model_dump_json(indent=2)),
            (f"{input_rel}/profile.json", request.dataset_profile.model_dump_json(indent=2)),
            (f"{input_rel}/task.json", request.task_assessment.model_dump_json(indent=2)),
        ]
        if request.job_config is not None:
            inputs_to_write.append(
                (
                    f"{input_rel}/job_config.json",
                    json.dumps(request.job_config, indent=2, sort_keys=True),
                )
            )
        for rel_name, content in inputs_to_write:
            write_out = atomic_write_text(self._workspace, rel_name, content)
            if not write_out.ok:
                safe_delete_directory(self._workspace, base_rel)
                return SandboxExecutionResult(
                    run_id=request.run_id,
                    candidate_id=request.candidate_id,
                    correlation_id=request.correlation_id,
                    status=ExecutionOutcomeStatus.INFRASTRUCTURE_FAILED,
                    validation_report=val_report,
                    policy_report=policy_report,
                    ml_integrity_checks=ml_checks,
                    termination_reason="input_write_failed",
                    cleanup_status=CleanupStatus.SUCCEEDED,
                    lease_release_ready=True,
                    started_at=started_at,
                    finished_at=utc_now(),
                    error=make_sandbox_error(
                        SandboxErrorCode.SANDBOX_INFRASTRUCTURE_FAILED,
                        "Failed to stage structured inputs for sandbox worker",
                        category=ErrorCategory.PERSISTENCE,
                    ),
                )

        # 7. Run container & ensure temporary resource cleanup in finally.
        container_name = f"automl_sbx_{exec_token[:40]}"
        raw: RawContainerRun
        worker_payload: dict[str, Any] = {}
        fs_cleanup_ok = True
        fs_cleanup_err: str | None = None

        try:
            raw = self._adapter.run_container(
                container_name=container_name,
                request=request,
                input_host_dir=input_host_dir,
                output_host_dir=output_host_dir,
                dataset_host_file=dataset_host_file,
                cancel_event=cancel_event,
            )
            worker_file = output_host_dir / "worker_result.json"
            if worker_file.is_file():
                try:
                    worker_payload = json.loads(worker_file.read_text(encoding="utf-8"))
                except Exception:
                    worker_payload = {
                        "status": "failed",
                        "failure_reasons": ["Malformed worker output"],
                    }
        finally:
            del_out = safe_delete_directory(self._workspace, base_rel)
            if not del_out.ok:
                fs_cleanup_ok = False
                fs_cleanup_err = (
                    del_out.error.message if del_out.error is not None else "Temp cleanup failed"
                )

        cleanup_ok = raw.cleanup_ok and fs_cleanup_ok
        cleanup_errors = [err for err in (raw.cleanup_error, fs_cleanup_err) if err]
        cleanup_error_msg = "; ".join(cleanup_errors) if cleanup_errors else None
        cleanup_status = CleanupStatus.SUCCEEDED if cleanup_ok else CleanupStatus.FAILED

        safe_stdout, trunc_out = sanitize_sandbox_output(
            raw.stdout, max_bytes=self._settings.max_stdout_bytes
        )
        safe_stderr, trunc_err = sanitize_sandbox_output(
            raw.stderr, max_bytes=self._settings.max_stderr_bytes
        )

        effective_limits = raw.effective_limits or EffectiveResourceLimits(
            cpu_limit=request.policy.limits.cpu_limit,
            memory_mb=request.policy.limits.memory_mb,
            disk_mb=request.policy.limits.disk_mb,
            pids_limit=request.policy.limits.pids_limit,
            timeout_seconds=request.policy.limits.timeout_seconds,
            network_disabled=request.policy.network_disabled,
            user=request.policy.non_root_user,
            read_only_root_fs=request.policy.read_only_root_fs,
            capabilities_dropped=request.policy.drop_all_capabilities,
            no_new_privileges=request.policy.no_new_privileges,
            verified_by_runtime=False,
        )
        observed = ObservedResourceMetrics(
            duration_seconds=raw.duration_seconds,
            exit_code=raw.exit_code,
            oom_killed=raw.oom_killed,
        )

        # 8. Deterministic terminal outcome classification (P4.5).
        err_info: ErrorInfo | None = None
        if not cleanup_ok:
            status = ExecutionOutcomeStatus.CLEANUP_FAILED
            term_reason = "cleanup_failed"
            err_info = make_sandbox_error(
                SandboxErrorCode.CLEANUP_FAILED,
                cleanup_error_msg or "Sandbox container or temporary directory cleanup failed",
                category=ErrorCategory.PERSISTENCE,
            )
        elif raw.cancelled:
            status = ExecutionOutcomeStatus.CANCELLED
            term_reason = "cancelled"
            err_info = make_sandbox_error(
                SandboxErrorCode.CANCELLED,
                "Sandbox execution terminated by cancellation signal",
                category=ErrorCategory.EXECUTION,
            )
        elif raw.timed_out:
            status = ExecutionOutcomeStatus.TIMED_OUT
            term_reason = "wall_clock_timeout"
            err_info = make_sandbox_error(
                SandboxErrorCode.TIMEOUT,
                f"Sandbox exceeded wall-clock timeout ({request.policy.limits.timeout_seconds}s)",
                category=ErrorCategory.RESOURCE,
            )
        elif raw.oom_killed or raw.exit_code == 137:
            status = ExecutionOutcomeStatus.RESOURCE_LIMIT_TERMINATED
            term_reason = "oom_or_resource_limit"
            err_info = make_sandbox_error(
                SandboxErrorCode.RESOURCE_LIMIT_TERMINATED,
                "Sandbox execution terminated due to memory/resource limit",
                category=ErrorCategory.RESOURCE,
            )
        elif raw.infrastructure_error is not None:
            status = ExecutionOutcomeStatus.INFRASTRUCTURE_FAILED
            term_reason = "infrastructure_error"
            err_info = make_sandbox_error(
                SandboxErrorCode.SANDBOX_INFRASTRUCTURE_FAILED,
                raw.infrastructure_error,
                category=ErrorCategory.PROVIDER,
                retryable=True,
            )
        elif raw.exit_code == 0 and worker_payload.get("status") == "succeeded":
            status = ExecutionOutcomeStatus.SUCCEEDED
            term_reason = "completed"
        else:
            status = ExecutionOutcomeStatus.CANDIDATE_FAILED
            term_reason = f"candidate_exit_{raw.exit_code}"
            reasons = worker_payload.get("failure_reasons") or [
                f"Candidate worker exited with code {raw.exit_code}"
            ]
            err_info = make_sandbox_error(
                SandboxErrorCode.CANDIDATE_RUNTIME_FAILED,
                "; ".join(str(r) for r in reasons)[:1500],
                category=ErrorCategory.EXECUTION,
            )

        provenance = {
            "spec_version": request.spec.spec_version,
            "registry_version": request.spec.registry_version,
            "spec_config_hash": request.spec.config_hash(),
            "runtime_image": request.policy.image,
            "worker_mode": request.policy.worker_mode,
        }
        if "full_config_hash" in worker_payload:
            provenance["full_config_hash"] = worker_payload["full_config_hash"]

        return SandboxExecutionResult(
            run_id=request.run_id,
            candidate_id=request.candidate_id,
            correlation_id=request.correlation_id,
            status=status,
            validation_report=val_report,
            policy_report=policy_report,
            ml_integrity_checks=ml_checks,
            effective_limits=effective_limits,
            observed_metrics=observed,
            termination_reason=term_reason,
            cleanup_status=cleanup_status,
            cleanup_error=cleanup_error_msg,
            lease_release_ready=cleanup_ok,
            stdout=safe_stdout,
            stderr=safe_stderr,
            output_truncated=(trunc_out or trunc_err),
            worker_output=worker_payload,
            provenance=provenance,
            docker_limitations_notice=DOCKER_LIMITATIONS_NOTICE,
            started_at=started_at,
            finished_at=utc_now(),
            error=err_info,
        )


class P4ExecutionTerminator:
    """Authoritative P4 execution terminator implementing D1's ExecutionTerminator protocol."""

    def __init__(self, adapter: SandboxRuntimeAdapter | None = None) -> None:
        self._adapter = adapter if adapter is not None else DockerCliSandboxAdapter()
        self._lock = threading.RLock()
        self._executions: dict[str, list[tuple[str | None, threading.Event | None]]] = {}

    def register_execution(
        self,
        run_id: str,
        *,
        container_name: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        """Track an active sandbox container or cancellation event for a run."""
        with self._lock:
            entries = self._executions.setdefault(run_id, [])
            entry = (container_name, cancel_event)
            if entry not in entries:
                entries.append(entry)

    def unregister_execution(
        self,
        run_id: str,
        *,
        container_name: str | None = None,
    ) -> None:
        """Remove completed sandbox execution registrations for a run."""
        with self._lock:
            if run_id not in self._executions:
                return
            if container_name is None:
                self._executions.pop(run_id, None)
                return
            remaining = [
                entry for entry in self._executions[run_id] if entry[0] != container_name
            ]
            if remaining:
                self._executions[run_id] = remaining
            else:
                self._executions.pop(run_id, None)

    def terminate_run(self, run_id: str, *, dataset_id: str, version_id: str) -> bool:
        """Signal cooperative cancellation and verify container cleanup for an active run."""
        del dataset_id, version_id  # Scope is tracked by D1; P4 owns execution cleanup.
        with self._lock:
            entries = list(self._executions.get(run_id, ()))
        if not entries:
            return False

        all_ok = True
        for container_name, cancel_event in entries:
            if cancel_event is not None:
                cancel_event.set()
            if container_name is not None:
                try:
                    cleaned, _ = self._adapter.cleanup_container(container_name)
                except Exception:  # noqa: BLE001
                    cleaned = False
                if not cleaned:
                    all_ok = False
        if all_ok:
            self.unregister_execution(run_id)
        return all_ok
