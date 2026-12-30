"""F3-composed typed schemas for F2 Local LLM Runtime (F2.2 / F2.4 / XIV-11, XIV-13)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Annotated, Any

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    WithJsonSchema,
    field_validator,
    model_validator,
)

from agentic_automl.contracts import (
    BudgetReference,
    ContractMetadata,
    CorrelationId,
    ErrorInfo,
    PrivacyDecisionReference,
    RequestId,
    RunId,
    TaskId,
    UtcDatetime,
    utc_now,
)
from agentic_automl.contracts.metadata import unfreeze_value, validate_producer_name


def _freeze_json_value(value: Any, *, path: str = "<json>") -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float is not allowed at '{path}'")
        return value
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(f"JSON object keys must be strings at '{path}'")
            frozen[k] = _freeze_json_value(v, path=f"{path}.{k}")
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze_json_value(item, path=f"{path}[{idx}]")
            for idx, item in enumerate(value)
        )
    raise ValueError(f"Non-JSON-compatible value '{type(value).__name__}' at '{path}'")


def _freeze_json_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("Expected a JSON object mapping")
    frozen = _freeze_json_value(value)
    if not isinstance(frozen, Mapping):
        raise ValueError("Expected a JSON object mapping")
    return frozen


FrozenJsonMap = Annotated[
    Mapping[str, Any],
    AfterValidator(_freeze_json_mapping),
    PlainSerializer(unfreeze_value, return_type=dict[str, Any]),
    WithJsonSchema({"type": "object"}),
]


class LLMErrorCode(StrEnum):
    """Normalized F2-domain error codes mapped onto F3 ErrorInfo envelopes."""

    RUNTIME_UNAVAILABLE = "F2.RUNTIME_UNAVAILABLE"
    MODEL_UNAVAILABLE = "F2.MODEL_UNAVAILABLE"
    CONNECTION_FAILED = "F2.CONNECTION_FAILED"
    INFERENCE_TIMEOUT = "F2.INFERENCE_TIMEOUT"
    CAPACITY_EXCEEDED = "F2.CAPACITY_EXCEEDED"
    DEADLINE_EXCEEDED = "F2.DEADLINE_EXCEEDED"
    INVALID_REQUEST = "F2.INVALID_REQUEST"
    INVALID_CONFIGURATION = "F2.INVALID_CONFIGURATION"
    CONTEXT_WINDOW_EXCEEDED = "F2.CONTEXT_WINDOW_EXCEEDED"
    PRIVACY_GATE_REJECTED = "F2.PRIVACY_GATE_REJECTED"
    UNSUPPORTED_RESPONSE_FORMAT = "F2.UNSUPPORTED_RESPONSE_FORMAT"
    EMPTY_RESPONSE = "F2.EMPTY_RESPONSE"
    STRUCTURED_OUTPUT_PARSE_FAILED = "F2.STRUCTURED_OUTPUT_PARSE_FAILED"
    PROVIDER_INTERNAL_ERROR = "F2.PROVIDER_INTERNAL_ERROR"


class RuntimeStatus(StrEnum):
    """Local LLM runtime process connectivity status."""

    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    ERROR = "error"


class ModelAvailability(StrEnum):
    """Configured model availability status distinct from runtime status."""

    AVAILABLE = "available"
    MISSING = "missing"
    UNKNOWN = "unknown"


class ReadinessReport(BaseModel):
    """Non-blocking startup and pre-inference runtime/model readiness snapshot."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="f2.readiness_report")
    )
    provider: str = Field(min_length=1, max_length=64)
    endpoint: str = Field(min_length=1, max_length=256)
    configured_model: str = Field(min_length=1, max_length=128)
    runtime_status: RuntimeStatus
    model_availability: ModelAvailability
    runtime_version: str | None = None
    model_digest: str | None = None
    available_models: tuple[str, ...] = ()
    checked_at: UtcDatetime = Field(default_factory=utc_now)
    error: ErrorInfo | None = None

    @property
    def is_ready(self) -> bool:
        """Return True only when both runtime and configured model are available."""
        return (
            self.runtime_status == RuntimeStatus.AVAILABLE
            and self.model_availability == ModelAvailability.AVAILABLE
        )

    @model_validator(mode="after")
    def _validate_metadata(self) -> ReadinessReport:
        if self.metadata.schema_name != "f2.readiness_report":
            raise ValueError("ReadinessReport metadata.schema_name must be 'f2.readiness_report'")
        return self


class MessageRole(StrEnum):
    """Supported chat roles for local inference requests."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class LLMMessage(BaseModel):
    """Single prompt message in an inference request."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    role: MessageRole
    content: str = Field(min_length=1)


class ResponseFormatMode(StrEnum):
    """Supported output constraints requested by calling agents."""

    JSON_SCHEMA = "json_schema"
    JSON_OBJECT = "json_object"
    TEXT = "text"


class StructuredOutputSpec(BaseModel):
    """Requested output format and schema identity/version for structured responses."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    mode: ResponseFormatMode = ResponseFormatMode.JSON_SCHEMA
    schema_name: str | None = Field(default=None, min_length=2, max_length=128)
    schema_version: str | None = Field(default=None, min_length=1, max_length=32)
    json_schema: FrozenJsonMap | None = None
    allow_json_mode_fallback: bool = False

    @model_validator(mode="after")
    def _validate_spec(self) -> StructuredOutputSpec:
        if self.mode == ResponseFormatMode.JSON_SCHEMA:
            if not self.schema_name or not self.schema_version:
                raise ValueError(
                    "StructuredOutputSpec with mode='json_schema' requires "
                    "schema_name and schema_version"
                )
            if self.json_schema is None or (
                "type" not in self.json_schema and "properties" not in self.json_schema
            ):
                raise ValueError(
                    "StructuredOutputSpec with mode='json_schema' requires a json_schema "
                    "containing 'type' or 'properties'"
                )
        elif self.mode == ResponseFormatMode.JSON_OBJECT and (
            not self.schema_name or not self.schema_version
        ):
            raise ValueError(
                "StructuredOutputSpec with mode='json_object' requires "
                "schema_name and schema_version"
            )
        return self


class GenerationOverrides(BaseModel):
    """Bounded agent-level overrides (arbitrary provider options are rejected)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_output_tokens: int | None = Field(default=None, ge=1, le=32768)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)


class EffectiveGenerationConfig(BaseModel):
    """Resolved generation parameters actually applied for reproducibility."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    temperature: float
    max_output_tokens: int
    top_p: float
    context_window_tokens: int
    seed: int | None = None


class InferenceRequest(BaseModel):
    """Typed F2 inference request composing F3 correlation, budget, and D4 privacy refs."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="f2.inference_request")
    )
    request_id: RequestId
    run_id: RunId
    correlation_id: CorrelationId
    task_id: TaskId | None = None
    requester: str = Field(min_length=1, max_length=128)
    messages: tuple[LLMMessage, ...] = Field(min_length=1)
    response_format: StructuredOutputSpec
    generation_overrides: GenerationOverrides | None = None
    budget: BudgetReference | None = None
    contains_dataset_context: bool = False
    privacy_decision: PrivacyDecisionReference | None = None
    created_at: UtcDatetime = Field(default_factory=utc_now)

    @field_validator("requester")
    @classmethod
    def _validate_requester(cls, value: str) -> str:
        validated = validate_producer_name(value)
        if validated is None:
            raise ValueError("requester is required")
        return validated

    @model_validator(mode="after")
    def _validate_alignment(self) -> InferenceRequest:
        if self.metadata.schema_name != "f2.inference_request":
            raise ValueError("InferenceRequest metadata.schema_name must be 'f2.inference_request'")
        for field_name in ("run_id", "correlation_id", "request_id"):
            meta_val = getattr(self.metadata, field_name)
            own_val = getattr(self, field_name)
            if meta_val is not None and own_val is not None and meta_val != own_val:
                raise ValueError(
                    f"InferenceRequest metadata.{field_name} must match {field_name}"
                )
        return self


class InferenceStatus(StrEnum):
    """Normalized outcome states for an F2 inference call."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"


class UsageMetrics(BaseModel):
    """Token/usage metadata returned by the local runtime where available."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class InferenceResponse(BaseModel):
    """Normalized F2 inference response composing F3 metadata and ErrorInfo."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    metadata: ContractMetadata = Field(
        default_factory=lambda: ContractMetadata(schema_name="f2.inference_response")
    )
    status: InferenceStatus
    request_id: RequestId
    run_id: RunId
    correlation_id: CorrelationId
    task_id: TaskId | None = None
    provider: str = Field(min_length=1, max_length=64)
    model_name: str = Field(min_length=1, max_length=128)
    model_digest: str | None = None
    runtime_version: str | None = None
    requested_schema_name: str | None = None
    requested_schema_version: str | None = None
    response_mode_used: ResponseFormatMode
    effective_generation: EffectiveGenerationConfig
    text_content: str | None = None
    parsed_json: FrozenJsonMap | None = None
    usage: UsageMetrics = Field(default_factory=UsageMetrics)
    attempts: int = Field(ge=0, le=2)
    retried: bool = False
    requested_at: UtcDatetime
    completed_at: UtcDatetime
    duration_ms: float = Field(ge=0.0)
    error: ErrorInfo | None = None

    @model_validator(mode="after")
    def _validate_response_invariants(self) -> InferenceResponse:
        if self.metadata.schema_name != "f2.inference_response":
            raise ValueError(
                "InferenceResponse metadata.schema_name must be 'f2.inference_response'"
            )
        if self.completed_at < self.requested_at:
            raise ValueError("InferenceResponse completed_at must be >= requested_at")
        if self.status == InferenceStatus.SUCCEEDED:
            if self.error is not None:
                raise ValueError("Successful InferenceResponse must not attach an error")
            if self.text_content is None and self.parsed_json is None:
                raise ValueError("Successful InferenceResponse must carry output content")
        else:
            if self.error is None:
                raise ValueError("Failed InferenceResponse must include a normalized ErrorInfo")
            if self.parsed_json is not None:
                raise ValueError("Failed InferenceResponse must not carry parsed_json")
        for field_name in ("run_id", "correlation_id", "request_id"):
            meta_val = getattr(self.metadata, field_name)
            own_val = getattr(self, field_name)
            if meta_val is not None and own_val is not None and meta_val != own_val:
                raise ValueError(
                    f"InferenceResponse metadata.{field_name} must match {field_name}"
                )
        return self
