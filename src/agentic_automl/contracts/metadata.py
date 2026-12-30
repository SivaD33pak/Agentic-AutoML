"""Shared contract metadata, versioning, UTC timestamps, and safe serialization (F3.1/F3.4)."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Collection, Mapping
from datetime import UTC, datetime
from enum import Enum
from types import MappingProxyType
from typing import Annotated, Any, TypeVar

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    SecretBytes,
    SecretStr,
    ValidationError,
    WithJsonSchema,
    field_validator,
)

from agentic_automl.contracts.identifiers import CorrelationId, RequestId, RunId

CURRENT_CONTRACT_VERSION = "1.0"
SUPPORTED_CONTRACT_VERSIONS: frozenset[str] = frozenset({CURRENT_CONTRACT_VERSION})

_SCHEMA_NAME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9._-]{1,127}$")
_SCHEMA_VERSION_RE = re.compile(r"^[0-9]+\.[0-9]+(?:\.[0-9]+)?$")
_PRODUCER_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9._:/-]{0,127}$")
_LOGICAL_LOCATOR_RE = re.compile(r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*$")

_SENSITIVE_KEY_EXACT = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "apikey",
        "credential",
        "credentials",
        "authorization",
        "ssn",
    }
)
_SENSITIVE_KEY_PHRASES = (
    "api_key",
    "private_key",
    "access_key",
    "raw_rows",
    "dataset_rows",
    "raw_records",
    "pii_values",
)
_BENIGN_TOKEN_KEYS = frozenset(
    {
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "max_tokens",
        "token_count",
        "input_tokens",
        "output_tokens",
        "context_tokens",
    }
)

_BEARER_SECRET_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-+/=]{4,}")
_PREFIX_SECRET_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{10,}|lin_api_[A-Za-z0-9]{10,})"
)
_PEM_HEADER_RE = re.compile(r"-----BEGIN\s+(?:[A-Z ]+\s+)?PRIVATE KEY-----")
_TRACEBACK_RE = re.compile(r"Traceback \(most recent call last\):")

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
_POSIX_COMMON_ABS_RE = re.compile(
    r"^/(?:etc|home|Users|var|tmp|root|opt|mnt|proc|dev|usr|bin|sbin|System|Library)(?:/|$)"
)
_POSIX_MULTI_SEGMENT_RE = re.compile(r"^/[^/\s]+/[^/\s]+")


class ContractValidationError(ValueError):
    """Deterministic validation error raised at F3 contract boundaries."""

    def __init__(
        self,
        message: str,
        *,
        issues: tuple[str, ...] = (),
        schema_name: str | None = None,
        schema_version: str | None = None,
    ) -> None:
        self.issues: tuple[str, ...] = tuple(issues)
        self.schema_name = schema_name
        self.schema_version = schema_version
        full_message = f"{message}: {'; '.join(self.issues)}" if self.issues else message
        super().__init__(full_message)


class UnsupportedContractVersionError(ContractValidationError):
    """Raised when an incoming shared contract carries an unsupported schema version."""

    def __init__(
        self,
        found_version: str,
        *,
        supported_versions: Collection[str] = SUPPORTED_CONTRACT_VERSIONS,
        schema_name: str | None = None,
    ) -> None:
        sorted_supported = tuple(sorted(supported_versions))
        self.found_version = found_version
        self.supported_versions = sorted_supported
        supported_text = ", ".join(sorted_supported)
        target = f" for schema '{schema_name}'" if schema_name else ""
        super().__init__(
            f"Unsupported contract version '{found_version}'{target}; "
            f"supported versions: [{supported_text}]",
            issues=(f"schema_version={found_version} not in [{supported_text}]",),
            schema_name=schema_name,
            schema_version=found_version,
        )


def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(UTC)


def ensure_utc_datetime(value: datetime) -> datetime:
    """Validate that a datetime is timezone-aware and normalize it to UTC."""
    if not isinstance(value, datetime):
        raise ValueError("Timestamp must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Timestamp must be timezone-aware (naive datetimes are rejected)")
    return value.astimezone(UTC)


UtcDatetime = Annotated[datetime, AfterValidator(ensure_utc_datetime)]


def is_sensitive_key(key: str) -> bool:
    """Return True if a metadata key name indicates secrets or raw sensitive records."""
    normalized = key.strip().lower()
    if normalized in _BENIGN_TOKEN_KEYS:
        return False
    underscored = re.sub(r"[.-]+", "_", normalized)
    parts = [part for part in underscored.split("_") if part]
    if any(part in _SENSITIVE_KEY_EXACT for part in parts):
        return True
    if any(re.search(rf"(?:^|_){phrase}(?:$|_)", underscored) for phrase in _SENSITIVE_KEY_PHRASES):
        return True
    return bool("token" in parts and normalized not in _BENIGN_TOKEN_KEYS)


def contains_secret_or_unsafe_text(text: str) -> str | None:
    """Return a safe reason if text appears to contain a secret, private key, or traceback."""
    if "\x00" in text:
        return "contains NUL byte"
    if _BEARER_SECRET_RE.search(text):
        return "contains bearer credential pattern"
    if _PREFIX_SECRET_RE.search(text):
        return "contains secret token prefix pattern"
    if _PEM_HEADER_RE.search(text):
        return "contains private key block"
    if _TRACEBACK_RE.search(text):
        return "contains raw Python traceback"
    return None


def is_unrestricted_filesystem_path(text: str) -> bool:
    """Return True if text looks like an unrestricted local/UNC/traversal filesystem path."""
    if "\x00" in text:
        return True
    stripped = text.strip()
    if not stripped:
        return False
    lowered = stripped.lower()
    if lowered.startswith(("http://", "https://")):
        return False
    if lowered.startswith("file://"):
        return True
    if _WINDOWS_DRIVE_RE.match(stripped):
        return True
    if stripped.startswith(("\\\\", "//")):
        return True
    if stripped.startswith(("~/", "~\\")):
        return True
    if re.search(r"(?:^|[\\/])\.\.(?:$|[\\/])", stripped):
        return True
    return bool(_POSIX_COMMON_ABS_RE.match(stripped) or _POSIX_MULTI_SEGMENT_RE.match(stripped))


def validate_safe_logical_locator(value: str) -> str:
    """Validate a safe relative forward-slash logical locator without storage internals."""
    if not isinstance(value, str):
        raise ValueError("logical_locator must be a string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("logical_locator must not be empty")
    if len(cleaned) > 256:
        raise ValueError("logical_locator must not exceed 256 characters")
    if "\\" in cleaned or ":" in cleaned or cleaned.startswith(("/", "~")):
        raise ValueError("logical_locator must be a relative forward-slash reference")
    segments = cleaned.split("/")
    if any(seg in {"", ".", ".."} for seg in segments):
        raise ValueError("logical_locator must not contain empty, '.', or '..' segments")
    if not _LOGICAL_LOCATOR_RE.fullmatch(cleaned):
        raise ValueError(
            "logical_locator may contain only [A-Za-z0-9._-] segments separated by '/'"
        )
    return cleaned


def empty_safe_mapping() -> Mapping[str, Any]:
    """Return an empty read-only mapping."""
    return MappingProxyType({})


def freeze_safe_value(
    value: Any,
    *,
    key_path: str = "",
    reject_paths: bool = True,
) -> Any:
    """Validate JSON-compatibility and privacy safety, returning deeply immutable structures."""
    location = key_path or "<value>"
    if isinstance(value, (SecretStr, SecretBytes)):
        raise ValueError(f"Secret value is not allowed at '{location}'")
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float is not allowed at '{location}'")
        return value
    if isinstance(value, Enum):
        return freeze_safe_value(value.value, key_path=location, reject_paths=reject_paths)
    if isinstance(value, str):
        unsafe_reason = contains_secret_or_unsafe_text(value)
        if unsafe_reason is not None:
            raise ValueError(f"Unsafe string at '{location}' ({unsafe_reason})")
        if reject_paths and is_unrestricted_filesystem_path(value):
            raise ValueError(
                f"Unrestricted filesystem path is not allowed in shared metadata at '{location}'"
            )
        return value
    if isinstance(value, Mapping):
        frozen_dict: dict[str, Any] = {}
        for raw_key, item_val in value.items():
            if not isinstance(raw_key, str):
                raise ValueError(f"Metadata mapping keys must be strings at '{location}'")
            cleaned_key = raw_key.strip()
            if not cleaned_key:
                raise ValueError(f"Metadata mapping keys must not be empty at '{location}'")
            if is_sensitive_key(cleaned_key):
                raise ValueError(f"Sensitive metadata key '{cleaned_key}' is not allowed")
            child_path = f"{location}.{cleaned_key}" if key_path else cleaned_key
            frozen_dict[cleaned_key] = freeze_safe_value(
                item_val,
                key_path=child_path,
                reject_paths=reject_paths,
            )
        return MappingProxyType(frozen_dict)
    if isinstance(value, (list, tuple)):
        return tuple(
            freeze_safe_value(item, key_path=f"{location}[{idx}]", reject_paths=reject_paths)
            for idx, item in enumerate(value)
        )
    raise ValueError(
        f"Unsupported non-JSON-compatible type '{type(value).__name__}' at '{location}'"
    )


def freeze_safe_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    """Validate and deeply freeze a metadata mapping into MappingProxyType."""
    if not isinstance(value, Mapping):
        raise ValueError("Expected a mapping for metadata")
    frozen = freeze_safe_value(value)
    if not isinstance(frozen, Mapping):
        raise ValueError("Expected a mapping for metadata")
    return frozen


def freeze_string_map(value: Mapping[str, str]) -> Mapping[str, str]:
    """Validate and deeply freeze a string-to-string mapping into MappingProxyType."""
    if not isinstance(value, Mapping):
        raise ValueError("Expected a mapping of string values")
    frozen: dict[str, str] = {}
    for raw_key, raw_val in value.items():
        if not isinstance(raw_key, str) or not isinstance(raw_val, str):
            raise ValueError("String map keys and values must be strings")
        key = raw_key.strip()
        val = raw_val.strip()
        if not key or not val:
            raise ValueError("String map keys and values must not be empty")
        if is_sensitive_key(key):
            raise ValueError(f"Sensitive key '{key}' is not allowed")
        unsafe_reason = contains_secret_or_unsafe_text(val)
        if unsafe_reason is not None:
            raise ValueError(f"Unsafe value for '{key}' ({unsafe_reason})")
        frozen[key] = val
    return MappingProxyType(frozen)


def unfreeze_value(value: Any) -> Any:
    """Convert frozen MappingProxyType/tuple containers to plain dict/list for JSON export."""
    if isinstance(value, Mapping):
        return {str(k): unfreeze_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [unfreeze_value(item) for item in value]
    return value


SafeMetadataMap = Annotated[
    Mapping[str, Any],
    AfterValidator(freeze_safe_mapping),
    PlainSerializer(unfreeze_value, return_type=dict[str, Any]),
    WithJsonSchema({"type": "object"}),
]

SafeStringMap = Annotated[
    Mapping[str, str],
    AfterValidator(freeze_string_map),
    PlainSerializer(unfreeze_value, return_type=dict[str, str]),
    WithJsonSchema({"type": "object", "additionalProperties": {"type": "string"}}),
]


def validate_schema_version(
    version: str,
    *,
    supported: Collection[str] = SUPPORTED_CONTRACT_VERSIONS,
    schema_name: str | None = None,
) -> str:
    """Validate schema version format and reject unsupported versions."""
    if not isinstance(version, str):
        raise ContractValidationError(
            "Invalid schema_version",
            issues=("schema_version must be a string",),
            schema_name=schema_name,
        )
    cleaned = version.strip()
    if not _SCHEMA_VERSION_RE.fullmatch(cleaned):
        raise ContractValidationError(
            "Invalid schema_version format",
            issues=(f"schema_version '{cleaned}' must match MAJOR.MINOR[.PATCH]",),
            schema_name=schema_name,
            schema_version=cleaned,
        )
    if cleaned not in supported:
        raise UnsupportedContractVersionError(
            cleaned,
            supported_versions=supported,
            schema_name=schema_name,
        )
    return cleaned


def validate_producer_name(value: str | None) -> str | None:
    """Validate optional producer component identity."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("producer must be a string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("producer must not be empty when supplied")
    if not _PRODUCER_RE.fullmatch(cleaned):
        raise ValueError(
            "producer must start with a letter and contain only [A-Za-z0-9._:/-]"
        )
    return cleaned


class ContractMetadata(BaseModel):
    """Common schema identity, version, UTC timestamp, and correlation metadata (F3.1)."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    schema_name: str = Field(min_length=2, max_length=128)
    schema_version: str = Field(default=CURRENT_CONTRACT_VERSION)
    created_at: UtcDatetime = Field(default_factory=utc_now)
    producer: str | None = Field(default=None)
    run_id: RunId | None = None
    correlation_id: CorrelationId | None = None
    request_id: RequestId | None = None

    @field_validator("schema_name")
    @classmethod
    def _validate_schema_name(cls, value: str) -> str:
        if not _SCHEMA_NAME_RE.fullmatch(value):
            raise ValueError(
                "schema_name must start with a letter and contain only [A-Za-z0-9._-]"
            )
        return value

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        return validate_schema_version(value)

    @field_validator("producer")
    @classmethod
    def _validate_producer(cls, value: str | None) -> str | None:
        return validate_producer_name(value)


def assert_supported_version(
    metadata: ContractMetadata,
    *,
    expected_schema_name: str | None = None,
    supported: Collection[str] = SUPPORTED_CONTRACT_VERSIONS,
) -> None:
    """Assert that ContractMetadata matches expected schema name and supported version."""
    validate_schema_version(
        metadata.schema_version,
        supported=supported,
        schema_name=metadata.schema_name,
    )
    if expected_schema_name is not None and metadata.schema_name != expected_schema_name:
        raise ContractValidationError(
            "Unexpected contract schema_name",
            issues=(
                f"expected '{expected_schema_name}', got '{metadata.schema_name}'",
            ),
            schema_name=metadata.schema_name,
            schema_version=metadata.schema_version,
        )


ModelT = TypeVar("ModelT", bound=BaseModel)


def _reject_json_constant(constant: str) -> Any:
    raise ValueError(f"Non-standard JSON constant '{constant}' is not allowed")


def _extract_raw_schema_hints(data: Mapping[str, Any]) -> tuple[str | None, Any]:
    raw_meta = data.get("metadata")
    if isinstance(raw_meta, Mapping):
        raw_name = raw_meta.get("schema_name")
        raw_version = raw_meta.get("schema_version")
        return (
            raw_name if isinstance(raw_name, str) else None,
            raw_version,
        )
    raw_name = data.get("schema_name")
    raw_version = data.get("schema_version")
    return (raw_name if isinstance(raw_name, str) else None, raw_version)


def _format_pydantic_error(
    exc: ValidationError,
    *,
    schema_name: str | None = None,
    schema_version: str | None = None,
) -> ContractValidationError:
    issues: list[str] = []
    for err in exc.errors(include_url=False):
        loc_parts = [str(part) for part in err.get("loc", ())]
        loc = ".".join(loc_parts) if loc_parts else "<contract>"
        msg = err.get("msg", "validation failed")
        if any(is_sensitive_key(part) for part in loc_parts):
            issues.append(f"{loc}: validation failed (sensitive field omitted)")
        else:
            issues.append(f"{loc}: {msg}")
    return ContractValidationError(
        "Contract validation failed",
        issues=tuple(issues),
        schema_name=schema_name,
        schema_version=schema_version,
    )


def serialize_contract_json(contract: BaseModel, *, indent: int | None = None) -> str:
    """Serialize an F3 or domain-composed Pydantic contract to a JSON string."""
    return contract.model_dump_json(indent=indent)


def validate_contract_payload(
    model_cls: type[ModelT],
    data: Mapping[str, Any],
    *,
    expected_schema_name: str | None = None,
    supported_versions: Collection[str] = SUPPORTED_CONTRACT_VERSIONS,
) -> ModelT:
    """Validate a mapping payload into a typed contract model with version enforcement."""
    if not isinstance(data, Mapping):
        raise ContractValidationError("Contract payload must be a JSON object/mapping")

    raw_schema_name, raw_schema_version = _extract_raw_schema_hints(data)
    if raw_schema_version is not None:
        validate_schema_version(
            raw_schema_version,
            supported=supported_versions,
            schema_name=raw_schema_name or expected_schema_name,
        )

    if (
        expected_schema_name is not None
        and raw_schema_name is not None
        and raw_schema_name.strip() != expected_schema_name
    ):
            raise ContractValidationError(
                "Unexpected contract schema_name",
                issues=(
                    f"expected '{expected_schema_name}', got '{raw_schema_name.strip()}'",
                ),
                schema_name=raw_schema_name.strip(),
                schema_version=raw_schema_version if isinstance(raw_schema_version, str) else None,
            )

    try:
        instance = model_cls.model_validate(data)
    except ValidationError as exc:
        raise _format_pydantic_error(
            exc,
            schema_name=raw_schema_name or expected_schema_name,
            schema_version=raw_schema_version if isinstance(raw_schema_version, str) else None,
        ) from exc

    meta = getattr(instance, "metadata", None)
    if isinstance(meta, ContractMetadata):
        assert_supported_version(
            meta,
            expected_schema_name=expected_schema_name,
            supported=supported_versions,
        )
    elif isinstance(instance, ContractMetadata):
        assert_supported_version(
            instance,
            expected_schema_name=expected_schema_name,
            supported=supported_versions,
        )
    return instance


def deserialize_contract_json(
    model_cls: type[ModelT],
    raw_json: str | bytes,
    *,
    expected_schema_name: str | None = None,
    supported_versions: Collection[str] = SUPPORTED_CONTRACT_VERSIONS,
) -> ModelT:
    """Parse JSON and validate into a typed contract model at a component boundary."""
    if not isinstance(raw_json, (str, bytes)):
        raise ContractValidationError("Contract JSON input must be str or bytes")
    try:
        parsed = json.loads(raw_json, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
        raise ContractValidationError(
            "Malformed contract JSON payload",
            issues=(str(exc),),
            schema_name=expected_schema_name,
        ) from exc

    if not isinstance(parsed, dict):
        raise ContractValidationError(
            "Contract JSON root must be a JSON object",
            issues=(f"got {type(parsed).__name__}",),
            schema_name=expected_schema_name,
        )

    return validate_contract_payload(
        model_cls,
        parsed,
        expected_schema_name=expected_schema_name,
        supported_versions=supported_versions,
    )
