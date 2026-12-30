"""Ollama local LLM provider adapter using Python stdlib HTTP transport (F2.1 / XIV-10)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from agentic_automl.contracts import ContractMetadata, ErrorCategory, ErrorInfo, ErrorSeverity
from agentic_automl.contracts.metadata import unfreeze_value
from agentic_automl.llm.provider import (
    LLMProvider,
    ProviderCallOutput,
    _ProviderCallFailure,
    _UnsupportedFormatError,
)
from agentic_automl.llm.schemas import (
    EffectiveGenerationConfig,
    InferenceRequest,
    LLMErrorCode,
    ModelAvailability,
    ReadinessReport,
    ResponseFormatMode,
    RuntimeStatus,
)
from agentic_automl.llm.settings import LLMSettings


@dataclass(frozen=True)
class HttpResponse:
    """Minimal HTTP response returned by an injectable HttpTransport."""

    status_code: int
    body: str


class HttpTransport(Protocol):
    """Minimal HTTP transport protocol allowing deterministic mocked unit testing."""

    def request(
        self,
        method: str,
        url: str,
        *,
        payload: Mapping[str, Any] | None = None,
        timeout_seconds: float,
    ) -> HttpResponse: ...


class UrllibHttpTransport:
    """Default stdlib HTTP transport over loopback Ollama REST API."""

    def request(
        self,
        method: str,
        url: str,
        *,
        payload: Mapping[str, Any] | None = None,
        timeout_seconds: float,
    ) -> HttpResponse:
        data: bytes | None = None
        headers: dict[str, str] = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                return HttpResponse(status_code=int(resp.status), body=body)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            return HttpResponse(status_code=int(exc.code), body=body)


def _model_matches(configured: str, candidate: str) -> bool:
    if configured == candidate:
        return True
    if ":" not in configured and candidate == f"{configured}:latest":
        return True
    return bool(":" not in candidate and configured == f"{candidate}:latest")


class OllamaProvider(LLMProvider):
    """Local Ollama adapter translating F2 requests to /api/tags, /api/version, and /api/chat."""

    def __init__(
        self,
        settings: LLMSettings,
        *,
        transport: HttpTransport | None = None,
    ) -> None:
        super().__init__(settings)
        self._transport: HttpTransport = transport or UrllibHttpTransport()

    def _safe_version_probe(self, timeout_seconds: float) -> str | None:
        try:
            resp = self._transport.request(
                "GET",
                f"{self._settings.endpoint}/api/version",
                timeout_seconds=timeout_seconds,
            )
            if resp.status_code == 200:
                data = json.loads(resp.body)
                version = data.get("version")
                return str(version) if version else None
        except Exception:
            return None
        return None

    def _probe_runtime_and_model(self, timeout_seconds: float) -> ReadinessReport:
        probe_timeout = min(timeout_seconds, self._settings.connect_timeout_seconds)
        try:
            resp = self._transport.request(
                "GET",
                f"{self._settings.endpoint}/api/tags",
                timeout_seconds=probe_timeout,
            )
        except (TimeoutError, urllib.error.URLError, OSError) as exc:
            return ReadinessReport(
                metadata=ContractMetadata(schema_name="f2.readiness_report", producer="F2.ollama"),
                provider=self._settings.provider,
                endpoint=self._settings.endpoint,
                configured_model=self._settings.model_name,
                runtime_status=RuntimeStatus.UNAVAILABLE,
                model_availability=ModelAvailability.UNKNOWN,
                error=ErrorInfo(
                    code=LLMErrorCode.RUNTIME_UNAVAILABLE.value,
                    category=ErrorCategory.PROVIDER,
                    severity=ErrorSeverity.WARNING,
                    message=f"Ollama runtime unreachable at {self._settings.endpoint}: {exc}",
                    retryable=True,
                    producer="F2.ollama",
                ),
            )

        if resp.status_code != 200:
            return ReadinessReport(
                metadata=ContractMetadata(schema_name="f2.readiness_report", producer="F2.ollama"),
                provider=self._settings.provider,
                endpoint=self._settings.endpoint,
                configured_model=self._settings.model_name,
                runtime_status=RuntimeStatus.ERROR,
                model_availability=ModelAvailability.UNKNOWN,
                error=ErrorInfo(
                    code=LLMErrorCode.PROVIDER_INTERNAL_ERROR.value,
                    category=ErrorCategory.PROVIDER,
                    severity=ErrorSeverity.ERROR,
                    message=f"Ollama /api/tags returned HTTP {resp.status_code}",
                    retryable=resp.status_code >= 500,
                    producer="F2.ollama",
                ),
            )

        try:
            payload = json.loads(resp.body)
            models = payload.get("models")
            if not isinstance(models, list):
                raise ValueError("Missing 'models' list in /api/tags response")
        except (json.JSONDecodeError, ValueError) as exc:
            return ReadinessReport(
                metadata=ContractMetadata(schema_name="f2.readiness_report", producer="F2.ollama"),
                provider=self._settings.provider,
                endpoint=self._settings.endpoint,
                configured_model=self._settings.model_name,
                runtime_status=RuntimeStatus.ERROR,
                model_availability=ModelAvailability.UNKNOWN,
                error=ErrorInfo(
                    code=LLMErrorCode.PROVIDER_INTERNAL_ERROR.value,
                    category=ErrorCategory.PROVIDER,
                    severity=ErrorSeverity.ERROR,
                    message=f"Malformed Ollama /api/tags payload: {exc}",
                    retryable=False,
                    producer="F2.ollama",
                ),
            )

        available_names: list[str] = []
        matched_digest: str | None = None
        for entry in models:
            if not isinstance(entry, Mapping):
                continue
            name = entry.get("name") or entry.get("model")
            if isinstance(name, str) and name.strip():
                cleaned_name = name.strip()
                available_names.append(cleaned_name)
                if _model_matches(self._settings.model_name, cleaned_name):
                    digest = entry.get("digest")
                    matched_digest = str(digest) if digest else None

        runtime_version = self._safe_version_probe(probe_timeout)
        is_model_present = any(
            _model_matches(self._settings.model_name, name) for name in available_names
        )

        if not is_model_present:
            return ReadinessReport(
                metadata=ContractMetadata(schema_name="f2.readiness_report", producer="F2.ollama"),
                provider=self._settings.provider,
                endpoint=self._settings.endpoint,
                configured_model=self._settings.model_name,
                runtime_status=RuntimeStatus.AVAILABLE,
                model_availability=ModelAvailability.MISSING,
                runtime_version=runtime_version,
                available_models=tuple(available_names),
                error=ErrorInfo(
                    code=LLMErrorCode.MODEL_UNAVAILABLE.value,
                    category=ErrorCategory.CONFIGURATION,
                    severity=ErrorSeverity.WARNING,
                    message=(
                        f"Configured model '{self._settings.model_name}' not found in local Ollama"
                    ),
                    retryable=False,
                    producer="F2.ollama",
                ),
            )

        return ReadinessReport(
            metadata=ContractMetadata(schema_name="f2.readiness_report", producer="F2.ollama"),
            provider=self._settings.provider,
            endpoint=self._settings.endpoint,
            configured_model=self._settings.model_name,
            runtime_status=RuntimeStatus.AVAILABLE,
            model_availability=ModelAvailability.AVAILABLE,
            runtime_version=runtime_version,
            model_digest=matched_digest,
            available_models=tuple(available_names),
        )

    def _execute_provider_call(
        self,
        *,
        request: InferenceRequest,
        effective_generation: EffectiveGenerationConfig,
        response_mode: ResponseFormatMode,
        timeout_seconds: float,
    ) -> ProviderCallOutput:
        options: dict[str, Any] = {
            "temperature": effective_generation.temperature,
            "num_predict": effective_generation.max_output_tokens,
            "top_p": effective_generation.top_p,
            "num_ctx": effective_generation.context_window_tokens,
        }
        if effective_generation.seed is not None:
            options["seed"] = effective_generation.seed

        chat_payload: dict[str, Any] = {
            "model": self._settings.model_name,
            "messages": [
                {"role": msg.role.value, "content": msg.content} for msg in request.messages
            ],
            "stream": False,
            "options": options,
        }
        if response_mode == ResponseFormatMode.JSON_SCHEMA:
            assert request.response_format.json_schema is not None
            chat_payload["format"] = unfreeze_value(request.response_format.json_schema)
        elif response_mode == ResponseFormatMode.JSON_OBJECT:
            chat_payload["format"] = "json"

        try:
            resp = self._transport.request(
                "POST",
                f"{self._settings.endpoint}/api/chat",
                payload=chat_payload,
                timeout_seconds=timeout_seconds,
            )
        except TimeoutError as exc:
            raise _ProviderCallFailure(
                LLMErrorCode.INFERENCE_TIMEOUT,
                ErrorCategory.PROVIDER,
                f"Ollama inference timed out after {timeout_seconds:.2f}s: {exc}",
                transient=True,
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise _ProviderCallFailure(
                    LLMErrorCode.INFERENCE_TIMEOUT,
                    ErrorCategory.PROVIDER,
                    f"Ollama inference timed out: {exc.reason}",
                    transient=True,
                ) from exc
            raise _ProviderCallFailure(
                LLMErrorCode.CONNECTION_FAILED,
                ErrorCategory.PROVIDER,
                f"Failed to connect to Ollama at {self._settings.endpoint}: {exc.reason}",
                transient=True,
            ) from exc
        except OSError as exc:
            raise _ProviderCallFailure(
                LLMErrorCode.CONNECTION_FAILED,
                ErrorCategory.PROVIDER,
                f"Transport error communicating with Ollama: {exc}",
                transient=True,
            ) from exc

        if resp.status_code == 404:
            raise _ProviderCallFailure(
                LLMErrorCode.MODEL_UNAVAILABLE,
                ErrorCategory.CONFIGURATION,
                f"Ollama reported model '{self._settings.model_name}' unavailable (HTTP 404)",
                transient=False,
            )
        if resp.status_code == 400:
            lowered = resp.body.lower()
            if "format" in lowered or "schema" in lowered:
                raise _UnsupportedFormatError(
                    "Ollama rejected requested structured output format (HTTP 400)"
                )
            raise _ProviderCallFailure(
                LLMErrorCode.INVALID_REQUEST,
                ErrorCategory.VALIDATION,
                "Ollama rejected the inference request (HTTP 400)",
                transient=False,
            )
        if resp.status_code >= 500:
            raise _ProviderCallFailure(
                LLMErrorCode.PROVIDER_INTERNAL_ERROR,
                ErrorCategory.PROVIDER,
                f"Ollama returned server error HTTP {resp.status_code}",
                transient=True,
            )
        if resp.status_code != 200:
            raise _ProviderCallFailure(
                LLMErrorCode.PROVIDER_INTERNAL_ERROR,
                ErrorCategory.PROVIDER,
                f"Ollama returned unexpected HTTP {resp.status_code}",
                transient=False,
            )

        try:
            body = json.loads(resp.body)
            if not isinstance(body, Mapping):
                raise ValueError("Ollama response must be a JSON object")
        except (json.JSONDecodeError, ValueError) as exc:
            raise _ProviderCallFailure(
                LLMErrorCode.PROVIDER_INTERNAL_ERROR,
                ErrorCategory.PROVIDER,
                f"Ollama returned malformed JSON envelope: {exc}",
                transient=False,
            ) from exc

        message_obj = body.get("message")
        text_content = ""
        if isinstance(message_obj, Mapping):
            raw_content = message_obj.get("content")
            if isinstance(raw_content, str):
                text_content = raw_content
        elif isinstance(body.get("response"), str):
            text_content = str(body["response"])

        done_raw = body.get("done")
        done = bool(done_raw) if done_raw is not None else True
        done_reason = str(body["done_reason"]) if body.get("done_reason") is not None else None
        prompt_tokens = body.get("prompt_eval_count")
        completion_tokens = body.get("eval_count")

        cached = self._cached_readiness
        return ProviderCallOutput(
            text_content=text_content,
            done=done,
            done_reason=done_reason,
            model_name=str(body.get("model") or self._settings.model_name),
            model_digest=cached.model_digest if cached is not None else None,
            runtime_version=cached.runtime_version if cached is not None else None,
            prompt_tokens=int(prompt_tokens) if isinstance(prompt_tokens, int) else None,
            completion_tokens=(
                int(completion_tokens) if isinstance(completion_tokens, int) else None
            ),
            response_mode_used=response_mode,
        )


def check_startup_llm_readiness(
    settings: LLMSettings,
    *,
    transport: HttpTransport | None = None,
) -> ReadinessReport:
    """Perform a non-blocking startup readiness check without failing app startup."""
    provider = OllamaProvider(settings, transport=transport)
    return provider.check_readiness(force_refresh=True)
