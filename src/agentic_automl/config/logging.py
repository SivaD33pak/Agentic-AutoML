"""Safe standard Python logging configuration for Agentic AutoML (F1.4)."""

from __future__ import annotations

import json
import logging
import re
import sys
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any, TextIO

from agentic_automl.config.errors import ConfigurationError
from agentic_automl.config.settings import (
    REDACTED_VALUE,
    AppSettings,
    LogFormat,
    is_sensitive_field_name,
)
from agentic_automl.config.workspace import ManagedWorkspace, WorkspaceArea

LOGGER_NAMESPACE = "agentic_automl"
_MANAGED_HANDLER_ATTR = "_agentic_automl_managed"

_KEY_VALUE_SECRET_RE = re.compile(
    r"(?i)\b(password|passwd|secret|token|api[_-]?key|credential|private[_-]?key|authorization)"
    r"(\s*[:=]\s*)(?:Bearer\s+)?([^\s,;\"'}\]]+)"
)
_BEARER_RE = re.compile(r"(?i)\b(Bearer\s+)([A-Za-z0-9._\-+/=]+)")


def _redact_text(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    masked = _KEY_VALUE_SECRET_RE.sub(
        lambda m: f"{m.group(1)}{m.group(2)}{REDACTED_VALUE}",
        text,
    )
    masked = _BEARER_RE.sub(lambda m: f"{m.group(1)}{REDACTED_VALUE}", masked)
    for secret in extra_secrets:
        if secret:
            masked = masked.replace(secret, REDACTED_VALUE)
    return masked


def _redact_arg(value: Any, extra_secrets: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        return _redact_text(value, extra_secrets)
    if isinstance(value, Mapping):
        return {
            k: REDACTED_VALUE
            if is_sensitive_field_name(str(k))
            else _redact_arg(v, extra_secrets)
            for k, v in value.items()
        }
    if isinstance(value, tuple):
        return tuple(_redact_arg(item, extra_secrets) for item in value)
    if isinstance(value, list):
        return [_redact_arg(item, extra_secrets) for item in value]
    return value


class SensitiveDataFilter(logging.Filter):
    """Logging filter that masks common credential patterns and sensitive extras."""

    def __init__(self, explicit_secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._explicit_secrets = tuple(s for s in explicit_secrets if s)

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = _redact_text(record.msg, self._explicit_secrets)
        if record.args:
            if isinstance(record.args, Mapping):
                record.args = {
                    k: REDACTED_VALUE
                    if is_sensitive_field_name(str(k))
                    else _redact_arg(v, self._explicit_secrets)
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(_redact_arg(a, self._explicit_secrets) for a in record.args)
            else:
                record.args = _redact_arg(record.args, self._explicit_secrets)

        for key in list(record.__dict__.keys()):
            if is_sensitive_field_name(key):
                record.__dict__[key] = REDACTED_VALUE
        return True


class TextLogFormatter(logging.Formatter):
    """Human-readable formatter that passes through optional F3 correlation fields."""

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(record.created, tz=UTC).isoformat()
        correlation_parts: list[str] = []
        for field in ("run_id", "correlation_id"):
            val = getattr(record, field, None)
            if val is not None:
                correlation_parts.append(f"{field}={val}")
        correlation_suffix = f" [{' '.join(correlation_parts)}]" if correlation_parts else ""
        message = record.getMessage()
        rendered = (
            f"{timestamp} | {record.levelname} | {record.name}{correlation_suffix} | {message}"
        )
        if record.exc_info:
            rendered = f"{rendered}\n{self.formatException(record.exc_info)}"
        return rendered


class JsonLogFormatter(logging.Formatter):
    """Structured JSON formatter that passes through optional F3 correlation fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for field in ("run_id", "correlation_id"):
            val = getattr(record, field, None)
            if val is not None:
                payload[field] = val
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def _clear_managed_handlers(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        if getattr(handler, _MANAGED_HANDLER_ATTR, False):
            logger.removeHandler(handler)
            handler.close()


def configure_logging(
    settings: AppSettings,
    workspace: ManagedWorkspace | None = None,
    *,
    stream: TextIO | None = None,
    logger_name: str = LOGGER_NAMESPACE,
    explicit_secrets: Iterable[str] = (),
) -> logging.Logger:
    """Initialize idempotent, secret-safe Python standard logging from AppSettings."""
    logger = logging.getLogger(logger_name)
    _clear_managed_handlers(logger)

    logger.setLevel(getattr(logging, settings.log_level.value))
    logger.propagate = False

    formatter: logging.Formatter = (
        JsonLogFormatter() if settings.log_format == LogFormat.JSON else TextLogFormatter()
    )
    redaction_filter = SensitiveDataFilter(explicit_secrets=explicit_secrets)

    stream_handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    stream_handler.setLevel(getattr(logging, settings.log_level.value))
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(redaction_filter)
    setattr(stream_handler, _MANAGED_HANDLER_ATTR, True)
    logger.addHandler(stream_handler)

    if settings.log_to_file:
        if workspace is None:
            raise ConfigurationError(
                "File logging is enabled (log_to_file=True), but no ManagedWorkspace was provided"
            )
        workspace.ensure_area(WorkspaceArea.LOGS)
        log_path = workspace.resolve_path(settings.log_file_name, area=WorkspaceArea.LOGS)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(getattr(logging, settings.log_level.value))
        file_handler.setFormatter(formatter)
        file_handler.addFilter(redaction_filter)
        setattr(file_handler, _MANAGED_HANDLER_ATTR, True)
        logger.addHandler(file_handler)

    return logger
