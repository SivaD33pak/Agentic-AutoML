"""Provider abstraction, D4 privacy gate, bounded retry, and concurrency control (F2)."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from agentic_automl.contracts import (
    ContractMetadata,
    ErrorCategory,
    ErrorInfo,
    ErrorSeverity,
    PrivacyDecisionStatus,
    utc_now,
)
from agentic_automl.contracts.metadata import unfreeze_value
from agentic_automl.llm.schemas import (
    EffectiveGenerationConfig,
    InferenceRequest,
    InferenceResponse,
    InferenceStatus,
    LLMErrorCode,
    ReadinessReport,
    ResponseFormatMode,
    RuntimeStatus,
    UsageMetrics,
    _freeze_json_mapping,
)
from agentic_automl.llm.settings import LLMSettings

_LLM_LOGGER = logging.getLogger("agentic_automl.llm")


class _ProviderCallFailure(Exception):
    """Internal normalized exception raised by concrete provider adapters."""

    def __init__(
        self,
        code: LLMErrorCode,
        category: ErrorCategory,
        message: str,
        *,
        transient: bool = False,
    ) -> None:
        self.code = code
        self.category = category
        self.transient = transient
        super().__init__(message)


class _UnsupportedFormatError(_ProviderCallFailure):
    """Raised when the configured provider/model does not support schema format."""

    def __init__(self, message: str) -> None:
        super().__init__(
            LLMErrorCode.UNSUPPORTED_RESPONSE_FORMAT,
            ErrorCategory.VALIDATION,
            message,
            transient=False,
        )


class _QueueCapacityError(Exception):
    """Raised when bounded concurrency queue capacity is exhausted."""


class _QueueWaitTimeoutError(Exception):
    """Raised when waiting for an inference concurrency slot times out."""


@dataclass(frozen=True)
class ProviderCallOutput:
    """Normalized raw provider output passed from an adapter to LLMProvider."""

    text_content: str
    done: bool
    done_reason: str | None
    model_name: str
    model_digest: str | None
    runtime_version: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    response_mode_used: ResponseFormatMode


class BoundedConcurrencyGate:
    """Deterministic bounded concurrency & queue-wait gate for local LLM calls (F2.3)."""

    def __init__(self, max_concurrent: int, max_queue_size: int) -> None:
        self._max_concurrent = max_concurrent
        self._max_queue_size = max_queue_size
        self._active = 0
        self._waiting = 0
        self._cond = threading.Condition()

    @property
    def active_count(self) -> int:
        with self._cond:
            return self._active

    @property
    def waiting_count(self) -> int:
        with self._cond:
            return self._waiting

    def acquire(self, *, wait_timeout_seconds: float) -> None:
        """Acquire an execution slot or raise _QueueCapacityError / _QueueWaitTimeoutError."""
        deadline = time.monotonic() + max(0.0, wait_timeout_seconds)
        with self._cond:
            if self._active < self._max_concurrent:
                self._active += 1
                return

            if self._waiting >= self._max_queue_size:
                raise _QueueCapacityError(
                    f"LLM inference queue saturated (active={self._active}, "
                    f"max_queue={self._max_queue_size})"
                )

            self._waiting += 1
            try:
                while self._active >= self._max_concurrent:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise _QueueWaitTimeoutError(
                            "Timed out waiting in bounded LLM inference queue"
                        )
                    self._cond.wait(timeout=remaining)
                self._active += 1
            finally:
                self._waiting -= 1

    def release(self) -> None:
        """Release an acquired execution slot and wake the next waiter."""
        with self._cond:
            if self._active > 0:
                self._active -= 1
            self._cond.notify()


def _reject_json_constant(constant: str) -> Any:
    raise ValueError(f"Non-standard JSON constant '{constant}' is not allowed")


def _matches_json_type(value: Any, expected_type: str) -> bool:
    if expected_type == "object":
        return isinstance(value, Mapping)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "null":
        return value is None
    return True


def _validate_against_json_schema(data: Any, schema: Mapping[str, Any], path: str = "$") -> None:
    expected_type = schema.get("type")
    if isinstance(expected_type, str):
        if not _matches_json_type(data, expected_type):
            raise ValueError(f"Field '{path}' expected type '{expected_type}'")
    elif isinstance(expected_type, list) and not any(
        isinstance(t, str) and _matches_json_type(data, t) for t in expected_type
    ):
        raise ValueError(f"Field '{path}' does not match allowed types {expected_type}")

    allowed_enum = schema.get("enum")
    if isinstance(allowed_enum, (list, tuple)) and data not in allowed_enum:
        raise ValueError(f"Field '{path}' value is not in allowed enum")

    if isinstance(data, Mapping):
        required = schema.get("required")
        if isinstance(required, (list, tuple)):
            for req_key in required:
                if req_key not in data:
                    raise ValueError(f"Missing required field '{path}.{req_key}'")
        properties = schema.get("properties")
        if isinstance(properties, Mapping):
            if schema.get("additionalProperties") is False:
                extra_keys = sorted(k for k in data if k not in properties)
                if extra_keys:
                    raise ValueError(
                        f"Unexpected additional properties at '{path}': {extra_keys}"
                    )
            for prop_key, prop_schema in properties.items():
                if prop_key in data and isinstance(prop_schema, Mapping):
                    _validate_against_json_schema(
                        data[prop_key], prop_schema, path=f"{path}.{prop_key}"
                    )
    elif isinstance(data, list):
        item_schema = schema.get("items")
        if isinstance(item_schema, Mapping):
            for idx, item in enumerate(data):
                _validate_against_json_schema(item, item_schema, path=f"{path}[{idx}]")


class LLMProvider(ABC):
    """Application-level local LLM runtime interface shared by agent consumers (F2)."""

    def __init__(self, settings: LLMSettings) -> None:
        self._settings = settings
        self._gate = BoundedConcurrencyGate(
            max_concurrent=settings.max_concurrent_requests,
            max_queue_size=settings.max_queue_size,
        )
        self._readiness_lock = threading.Lock()
        self._cached_readiness: ReadinessReport | None = None
        self._cached_readiness_at_monotonic: float = 0.0

    @property
    def settings(self) -> LLMSettings:
        """Return validated F2 runtime settings."""
        return self._settings

    @abstractmethod
    def _probe_runtime_and_model(self, timeout_seconds: float) -> ReadinessReport:
        """Probe runtime connectivity and configured-model availability without pulling."""

    @abstractmethod
    def _execute_provider_call(
        self,
        *,
        request: InferenceRequest,
        effective_generation: EffectiveGenerationConfig,
        response_mode: ResponseFormatMode,
        timeout_seconds: float,
    ) -> ProviderCallOutput:
        """Execute one non-streaming provider inference call."""

    def invalidate_readiness_cache(self) -> None:
        """Clear cached readiness state (e.g. after a connection failure)."""
        with self._readiness_lock:
            self._cached_readiness = None
            self._cached_readiness_at_monotonic = 0.0

    def check_readiness(self, *, force_refresh: bool = False) -> ReadinessReport:
        """Non-blocking runtime/model readiness probe with short-TTL caching when ready."""
        now_mono = time.monotonic()
        with self._readiness_lock:
            if (
                not force_refresh
                and self._cached_readiness is not None
                and self._cached_readiness.is_ready
                and (now_mono - self._cached_readiness_at_monotonic)
                <= self._settings.readiness_cache_ttl_seconds
            ):
                return self._cached_readiness

        report = self._probe_runtime_and_model(self._settings.readiness_timeout_seconds)
        with self._readiness_lock:
            self._cached_readiness = report
            self._cached_readiness_at_monotonic = time.monotonic()
        return report

    def _build_error(
        self,
        request: InferenceRequest,
        *,
        code: LLMErrorCode,
        category: ErrorCategory,
        message: str,
        retryable: bool,
        details: Mapping[str, Any] | None = None,
    ) -> ErrorInfo:
        return ErrorInfo(
            metadata=ContractMetadata(
                schema_name="f3.error_info",
                producer="F2",
                run_id=request.run_id,
                correlation_id=request.correlation_id,
                request_id=request.request_id,
            ),
            code=code.value,
            category=category,
            severity=ErrorSeverity.ERROR,
            message=message,
            retryable=retryable,
            details=dict(details) if details is not None else {},
            producer=f"F2.{self._settings.provider}",
            run_id=request.run_id,
            task_id=request.task_id,
            request_id=request.request_id,
            correlation_id=request.correlation_id,
        )

    def _resolve_generation_config(
        self, request: InferenceRequest
    ) -> tuple[EffectiveGenerationConfig | None, ErrorInfo | None]:
        overrides = request.generation_overrides
        temp = (
            overrides.temperature
            if overrides is not None and overrides.temperature is not None
            else self._settings.default_temperature
        )
        max_tokens = (
            overrides.max_output_tokens
            if overrides is not None and overrides.max_output_tokens is not None
            else self._settings.default_max_output_tokens
        )
        top_p = (
            overrides.top_p
            if overrides is not None and overrides.top_p is not None
            else self._settings.default_top_p
        )
        seed = (
            overrides.seed
            if overrides is not None and overrides.seed is not None
            else self._settings.default_seed
        )

        issues: list[str] = []
        if not (self._settings.min_temperature <= temp <= self._settings.max_temperature):
            issues.append(
                f"temperature={temp} outside [{self._settings.min_temperature}, "
                f"{self._settings.max_temperature}]"
            )
        if not (1 <= max_tokens <= self._settings.max_output_tokens_limit):
            issues.append(
                f"max_output_tokens={max_tokens} outside "
                f"[1, {self._settings.max_output_tokens_limit}]"
            )
        if not (0.0 < top_p <= 1.0):
            issues.append(f"top_p={top_p} outside (0.0, 1.0]")

        if issues:
            return None, self._build_error(
                request,
                code=LLMErrorCode.INVALID_REQUEST,
                category=ErrorCategory.VALIDATION,
                message="Generation overrides violate F2 bounds: " + "; ".join(issues),
                retryable=False,
                details={"issues": issues},
            )

        return (
            EffectiveGenerationConfig(
                temperature=temp,
                max_output_tokens=max_tokens,
                top_p=top_p,
                context_window_tokens=self._settings.context_window_tokens,
                seed=seed,
            ),
            None,
        )

    def _estimate_prompt_tokens(self, request: InferenceRequest) -> int:
        total_chars = sum(len(msg.role.value) + len(msg.content) for msg in request.messages)
        if request.response_format.json_schema is not None:
            schema_text = json.dumps(unfreeze_value(request.response_format.json_schema))
            total_chars += len(schema_text)
        per_msg_overhead = 8 * len(request.messages)
        return math.ceil(total_chars / self._settings.chars_per_token_estimate) + per_msg_overhead

    def _remaining_caller_deadline(self, request: InferenceRequest) -> float | None:
        budget = request.budget
        if budget is None:
            return None
        candidates: list[float] = []
        if budget.deadline_at is not None:
            candidates.append((budget.deadline_at - datetime.now(UTC)).total_seconds())
        if budget.timeout_seconds is not None:
            elapsed = max(0.0, (datetime.now(UTC) - request.created_at).total_seconds())
            candidates.append(budget.timeout_seconds - elapsed)
        return min(candidates) if candidates else None

    def _failure_response(
        self,
        request: InferenceRequest,
        *,
        requested_at: datetime,
        start_mono: float,
        effective_generation: EffectiveGenerationConfig,
        error: ErrorInfo,
        attempts: int,
        retried: bool,
        response_mode_used: ResponseFormatMode | None = None,
        model_digest: str | None = None,
        runtime_version: str | None = None,
        usage: UsageMetrics | None = None,
    ) -> InferenceResponse:
        completed_at = utc_now()
        duration_ms = round((time.monotonic() - start_mono) * 1000.0, 3)
        response = InferenceResponse(
            metadata=ContractMetadata(
                schema_name="f2.inference_response",
                producer=f"F2.{self._settings.provider}",
                run_id=request.run_id,
                correlation_id=request.correlation_id,
                request_id=request.request_id,
            ),
            status=InferenceStatus.FAILED,
            request_id=request.request_id,
            run_id=request.run_id,
            correlation_id=request.correlation_id,
            task_id=request.task_id,
            provider=self._settings.provider,
            model_name=self._settings.model_name,
            model_digest=model_digest,
            runtime_version=runtime_version,
            requested_schema_name=request.response_format.schema_name,
            requested_schema_version=request.response_format.schema_version,
            response_mode_used=response_mode_used or request.response_format.mode,
            effective_generation=effective_generation,
            text_content=None,
            parsed_json=None,
            usage=usage or UsageMetrics(),
            attempts=attempts,
            retried=retried,
            requested_at=requested_at,
            completed_at=completed_at,
            duration_ms=duration_ms,
            error=error,
        )
        self._log_outcome(request, response)
        return response

    def _log_outcome(self, request: InferenceRequest, response: InferenceResponse) -> None:
        # Operational metadata only — never log raw prompts, messages, or response content.
        _LLM_LOGGER.info(
            "llm_inference status=%s provider=%s model=%s requester=%s request_id=%s "
            "attempts=%d retried=%s duration_ms=%.2f error_code=%s",
            response.status.value,
            response.provider,
            response.model_name,
            request.requester,
            request.request_id,
            response.attempts,
            response.retried,
            response.duration_ms,
            response.error.code if response.error is not None else "none",
            extra={"run_id": request.run_id, "correlation_id": request.correlation_id},
        )

    def _parse_and_validate_output(
        self,
        request: InferenceRequest,
        call_output: ProviderCallOutput,
    ) -> tuple[Mapping[str, Any] | None, ErrorInfo | None]:
        if not call_output.done:
            return None, self._build_error(
                request,
                code=LLMErrorCode.STRUCTURED_OUTPUT_PARSE_FAILED,
                category=ErrorCategory.VALIDATION,
                message="Provider returned incomplete response (done=False)",
                retryable=False,
                details={"done_reason": call_output.done_reason},
            )

        raw_text = call_output.text_content
        if not raw_text or not raw_text.strip():
            return None, self._build_error(
                request,
                code=LLMErrorCode.EMPTY_RESPONSE,
                category=ErrorCategory.PROVIDER,
                message="Local LLM returned an empty response",
                retryable=False,
            )

        if request.response_format.mode == ResponseFormatMode.TEXT:
            return None, None

        try:
            parsed = json.loads(raw_text.strip(), parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError) as exc:
            return None, self._build_error(
                request,
                code=LLMErrorCode.STRUCTURED_OUTPUT_PARSE_FAILED,
                category=ErrorCategory.VALIDATION,
                message=f"Structured output is not valid JSON: {exc}",
                retryable=False,
                details={"schema_name": request.response_format.schema_name},
            )

        if not isinstance(parsed, dict):
            return None, self._build_error(
                request,
                code=LLMErrorCode.STRUCTURED_OUTPUT_PARSE_FAILED,
                category=ErrorCategory.VALIDATION,
                message="Structured output JSON root must be a JSON object",
                retryable=False,
                details={"root_type": type(parsed).__name__},
            )

        if request.response_format.json_schema is not None:
            try:
                _validate_against_json_schema(parsed, request.response_format.json_schema)
            except ValueError as exc:
                return None, self._build_error(
                    request,
                    code=LLMErrorCode.STRUCTURED_OUTPUT_PARSE_FAILED,
                    category=ErrorCategory.VALIDATION,
                    message=f"Structured output failed schema validation: {exc}",
                    retryable=False,
                    details={
                        "schema_name": request.response_format.schema_name,
                        "schema_version": request.response_format.schema_version,
                    },
                )

        return _freeze_json_mapping(parsed), None

    def infer(self, request: InferenceRequest) -> InferenceResponse:
        """Execute a bounded, privacy-gated local LLM inference request."""
        requested_at = utc_now()
        start_mono = time.monotonic()

        fallback_gen = EffectiveGenerationConfig(
            temperature=self._settings.default_temperature,
            max_output_tokens=self._settings.default_max_output_tokens,
            top_p=self._settings.default_top_p,
            context_window_tokens=self._settings.context_window_tokens,
            seed=self._settings.default_seed,
        )

        # 1. D4 privacy gate before any resource acquisition or provider call.
        if request.contains_dataset_context:
            decision = request.privacy_decision
            if decision is None or decision.status not in {
                PrivacyDecisionStatus.APPROVED,
                PrivacyDecisionStatus.REDACTED_APPROVED,
            }:
                status_val = decision.status.value if decision is not None else "missing"
                return self._failure_response(
                    request,
                    requested_at=requested_at,
                    start_mono=start_mono,
                    effective_generation=fallback_gen,
                    error=self._build_error(
                        request,
                        code=LLMErrorCode.PRIVACY_GATE_REJECTED,
                        category=ErrorCategory.PRIVACY,
                        message=(
                            "Dataset-derived context rejected by F2 privacy gate: "
                            f"D4 decision status is '{status_val}'"
                        ),
                        retryable=False,
                        details={"privacy_status": status_val},
                    ),
                    attempts=0,
                    retried=False,
                )

        # 2. Validate bounded generation overrides.
        effective_gen, gen_error = self._resolve_generation_config(request)
        if gen_error is not None or effective_gen is None:
            assert gen_error is not None
            return self._failure_response(
                request,
                requested_at=requested_at,
                start_mono=start_mono,
                effective_generation=fallback_gen,
                error=gen_error,
                attempts=0,
                retried=False,
            )

        # 3. Context-window validation without truncation or compression.
        estimated_prompt_tokens = self._estimate_prompt_tokens(request)
        if estimated_prompt_tokens + effective_gen.max_output_tokens > (
            self._settings.context_window_tokens
        ):
            return self._failure_response(
                request,
                requested_at=requested_at,
                start_mono=start_mono,
                effective_generation=effective_gen,
                error=self._build_error(
                    request,
                    code=LLMErrorCode.CONTEXT_WINDOW_EXCEEDED,
                    category=ErrorCategory.VALIDATION,
                    message=(
                        "Estimated prompt and requested max_output_tokens exceed configured "
                        "context_window_tokens without truncation"
                    ),
                    retryable=False,
                    details={
                        "estimated_prompt_tokens": estimated_prompt_tokens,
                        "max_output_tokens": effective_gen.max_output_tokens,
                        "context_window_tokens": self._settings.context_window_tokens,
                    },
                ),
                attempts=0,
                retried=False,
            )

        # 4. Caller deadline pre-check.
        caller_remaining = self._remaining_caller_deadline(request)
        if caller_remaining is not None and caller_remaining <= 0.0:
            return self._failure_response(
                request,
                requested_at=requested_at,
                start_mono=start_mono,
                effective_generation=effective_gen,
                error=self._build_error(
                    request,
                    code=LLMErrorCode.DEADLINE_EXCEEDED,
                    category=ErrorCategory.RESOURCE,
                    message="Caller deadline already expired before inference dispatch",
                    retryable=False,
                ),
                attempts=0,
                retried=False,
            )

        # 5. Bounded concurrency & queue gate.
        wait_limit = self._settings.queue_wait_timeout_seconds
        limited_by_caller = False
        if caller_remaining is not None and caller_remaining < wait_limit:
            wait_limit = caller_remaining
            limited_by_caller = True

        try:
            self._gate.acquire(wait_timeout_seconds=wait_limit)
        except _QueueCapacityError as exc:
            return self._failure_response(
                request,
                requested_at=requested_at,
                start_mono=start_mono,
                effective_generation=effective_gen,
                error=self._build_error(
                    request,
                    code=LLMErrorCode.CAPACITY_EXCEEDED,
                    category=ErrorCategory.RESOURCE,
                    message=str(exc),
                    retryable=True,
                ),
                attempts=0,
                retried=False,
            )
        except _QueueWaitTimeoutError as exc:
            err_code = (
                LLMErrorCode.DEADLINE_EXCEEDED
                if limited_by_caller
                else LLMErrorCode.CAPACITY_EXCEEDED
            )
            return self._failure_response(
                request,
                requested_at=requested_at,
                start_mono=start_mono,
                effective_generation=effective_gen,
                error=self._build_error(
                    request,
                    code=err_code,
                    category=ErrorCategory.RESOURCE,
                    message=str(exc),
                    retryable=not limited_by_caller,
                ),
                attempts=0,
                retried=False,
            )

        try:
            return self._infer_with_slot(
                request=request,
                requested_at=requested_at,
                start_mono=start_mono,
                effective_gen=effective_gen,
            )
        finally:
            self._gate.release()

    def _infer_with_slot(
        self,
        *,
        request: InferenceRequest,
        requested_at: datetime,
        start_mono: float,
        effective_gen: EffectiveGenerationConfig,
    ) -> InferenceResponse:
        # 6. Pre-inference readiness check (uses recent cached report when ready).
        readiness = self.check_readiness(force_refresh=False)
        if not readiness.is_ready:
            if readiness.runtime_status != RuntimeStatus.AVAILABLE:
                return self._failure_response(
                    request,
                    requested_at=requested_at,
                    start_mono=start_mono,
                    effective_generation=effective_gen,
                    error=self._build_error(
                        request,
                        code=LLMErrorCode.RUNTIME_UNAVAILABLE,
                        category=ErrorCategory.PROVIDER,
                        message="Local Ollama runtime is unavailable",
                        retryable=True,
                        details={"endpoint": self._settings.endpoint},
                    ),
                    attempts=0,
                    retried=False,
                    runtime_version=readiness.runtime_version,
                )
            return self._failure_response(
                request,
                requested_at=requested_at,
                start_mono=start_mono,
                effective_generation=effective_gen,
                error=self._build_error(
                    request,
                    code=LLMErrorCode.MODEL_UNAVAILABLE,
                    category=ErrorCategory.CONFIGURATION,
                    message=(
                        f"Configured model '{self._settings.model_name}' is not available "
                        "in local Ollama (automatic pull is disabled)"
                    ),
                    retryable=False,
                    details={"configured_model": self._settings.model_name},
                ),
                attempts=0,
                retried=False,
                runtime_version=readiness.runtime_version,
            )

        # 7. Bounded provider call with at most one transient retry.
        max_attempts = 1 + self._settings.max_retries
        attempts = 0
        retried = False
        active_mode = request.response_format.mode
        call_output: ProviderCallOutput | None = None

        while attempts < max_attempts:
            remaining = self._remaining_caller_deadline(request)
            if remaining is not None and remaining <= 0.0:
                return self._failure_response(
                    request,
                    requested_at=requested_at,
                    start_mono=start_mono,
                    effective_generation=effective_gen,
                    error=self._build_error(
                        request,
                        code=LLMErrorCode.DEADLINE_EXCEEDED,
                        category=ErrorCategory.RESOURCE,
                        message="Caller deadline exhausted before provider attempt",
                        retryable=False,
                    ),
                    attempts=attempts,
                    retried=retried,
                    response_mode_used=active_mode,
                )

            attempt_timeout = self._settings.inference_timeout_seconds
            if remaining is not None:
                attempt_timeout = min(attempt_timeout, remaining)

            attempts += 1
            try:
                try:
                    call_output = self._execute_provider_call(
                        request=request,
                        effective_generation=effective_gen,
                        response_mode=active_mode,
                        timeout_seconds=attempt_timeout,
                    )
                except _UnsupportedFormatError as fmt_exc:
                    if (
                        active_mode == ResponseFormatMode.JSON_SCHEMA
                        and request.response_format.allow_json_mode_fallback
                    ):
                        active_mode = ResponseFormatMode.JSON_OBJECT
                        remaining_fb = self._remaining_caller_deadline(request)
                        fb_timeout = (
                            min(self._settings.inference_timeout_seconds, remaining_fb)
                            if remaining_fb is not None
                            else self._settings.inference_timeout_seconds
                        )
                        if fb_timeout <= 0.0:
                            return self._failure_response(
                                request,
                                requested_at=requested_at,
                                start_mono=start_mono,
                                effective_generation=effective_gen,
                                error=self._build_error(
                                    request,
                                    code=LLMErrorCode.DEADLINE_EXCEEDED,
                                    category=ErrorCategory.RESOURCE,
                                    message="Caller deadline exhausted before JSON mode fallback",
                                    retryable=False,
                                ),
                                attempts=attempts,
                                retried=retried,
                                response_mode_used=active_mode,
                            )
                        call_output = self._execute_provider_call(
                            request=request,
                            effective_generation=effective_gen,
                            response_mode=active_mode,
                            timeout_seconds=fb_timeout,
                        )
                    else:
                        raise fmt_exc
                break
            except _ProviderCallFailure as exc:
                if exc.code in {
                    LLMErrorCode.CONNECTION_FAILED,
                    LLMErrorCode.RUNTIME_UNAVAILABLE,
                }:
                    self.invalidate_readiness_cache()

                if not exc.transient or attempts >= max_attempts:
                    return self._failure_response(
                        request,
                        requested_at=requested_at,
                        start_mono=start_mono,
                        effective_generation=effective_gen,
                        error=self._build_error(
                            request,
                            code=exc.code,
                            category=exc.category,
                            message=str(exc),
                            retryable=exc.transient,
                            details={"attempts": attempts},
                        ),
                        attempts=attempts,
                        retried=retried,
                        response_mode_used=active_mode,
                    )

                remaining_after = self._remaining_caller_deadline(request)
                backoff = self._settings.retry_backoff_seconds
                if remaining_after is not None and remaining_after <= backoff + 0.01:
                    return self._failure_response(
                        request,
                        requested_at=requested_at,
                        start_mono=start_mono,
                        effective_generation=effective_gen,
                        error=self._build_error(
                            request,
                            code=LLMErrorCode.DEADLINE_EXCEEDED,
                            category=ErrorCategory.RESOURCE,
                            message=(
                                "Insufficient caller deadline remaining for bounded retry after "
                                f"transient failure ({exc.code.value})"
                            ),
                            retryable=False,
                            details={"prior_error": exc.code.value},
                        ),
                        attempts=attempts,
                        retried=retried,
                        response_mode_used=active_mode,
                    )

                retried = True
                if backoff > 0.0:
                    time.sleep(backoff)

        assert call_output is not None

        # 8. Deterministic structured output parsing & validation.
        prompt_tokens = call_output.prompt_tokens
        completion_tokens = call_output.completion_tokens
        total_tokens = (
            prompt_tokens + completion_tokens
            if prompt_tokens is not None and completion_tokens is not None
            else None
        )
        usage = UsageMetrics(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

        parsed_json, parse_error = self._parse_and_validate_output(request, call_output)
        if parse_error is not None:
            return self._failure_response(
                request,
                requested_at=requested_at,
                start_mono=start_mono,
                effective_generation=effective_gen,
                error=parse_error,
                attempts=attempts,
                retried=retried,
                response_mode_used=call_output.response_mode_used,
                model_digest=call_output.model_digest,
                runtime_version=call_output.runtime_version,
                usage=usage,
            )

        completed_at = utc_now()
        duration_ms = round((time.monotonic() - start_mono) * 1000.0, 3)
        response = InferenceResponse(
            metadata=ContractMetadata(
                schema_name="f2.inference_response",
                producer=f"F2.{self._settings.provider}",
                run_id=request.run_id,
                correlation_id=request.correlation_id,
                request_id=request.request_id,
            ),
            status=InferenceStatus.SUCCEEDED,
            request_id=request.request_id,
            run_id=request.run_id,
            correlation_id=request.correlation_id,
            task_id=request.task_id,
            provider=self._settings.provider,
            model_name=call_output.model_name,
            model_digest=call_output.model_digest,
            runtime_version=call_output.runtime_version,
            requested_schema_name=request.response_format.schema_name,
            requested_schema_version=request.response_format.schema_version,
            response_mode_used=call_output.response_mode_used,
            effective_generation=effective_gen,
            text_content=call_output.text_content,
            parsed_json=parsed_json,
            usage=usage,
            attempts=attempts,
            retried=retried,
            requested_at=requested_at,
            completed_at=completed_at,
            duration_ms=duration_ms,
            error=None,
        )
        self._log_outcome(request, response)
        return response
