"""S1.3 Privacy-safe error/warning sanitization helpers for the UI layer."""

from __future__ import annotations

import re

from agentic_automl.contracts import ErrorCategory, ErrorInfo
from agentic_automl.ui.schemas import ErrorViewModel

_TRACEBACK_BLOCK_RE = re.compile(
    r"Traceback \(most recent call last\):[\s\S]*?(?=\n\n|\Z)",
    re.MULTILINE,
)
_FILE_FRAME_RE = re.compile(r'File\s+"[^"]+",\s+line\s+\d+(?:,\s+in\s+\S+)?')
_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s\"'<>|,;]+")
_UNC_PATH_RE = re.compile(r"\\\\[^\s\"'<>|,;]+")
_POSIX_HOST_PATH_RE = re.compile(
    r"/(?:Users|home|var|tmp|etc|opt|mnt|root|srv|private)/[^\s\"'<>|,;]+"
)
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-+/=]{4,}")
_SECRET_PREFIX_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{10,}|lin_api_[A-Za-z0-9]{10,})"
)
_KEY_VALUE_SECRET_RE = re.compile(
    r"(?i)\b(password|passwd|api[_-]?key|secret|token|credential)\s*[:=]\s*\S+"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"(?<![.\d-])\d{3}-\d{2}-\d{4}(?![.\d-])")
_CARD_RE = re.compile(r"(?<![.\d])(?:\d{4}[-\s]?){3}\d{4}(?![.\d])")

_GUIDANCE_BY_CATEGORY: dict[ErrorCategory, str] = {
    ErrorCategory.VALIDATION: (
        "Review dataset schema, target selection, and objective settings, then resubmit."
    ),
    ErrorCategory.PRIVACY: (
        "Verify local privacy policy and dataset permissions; raw sensitive records cannot "
        "be sent externally."
    ),
    ErrorCategory.RESOURCE: (
        "Reduce candidate/trial limits or increase run timeout within local hardware limits."
    ),
    ErrorCategory.PROVIDER: (
        "Confirm local Ollama or Docker daemon availability and retry the run."
    ),
    ErrorCategory.PERSISTENCE: (
        "Check local workspace permissions and disk space; historical records remain intact."
    ),
    ErrorCategory.EXECUTION: (
        "Inspect candidate warnings or adjust preprocessing/model configuration."
    ),
    ErrorCategory.CONFIGURATION: (
        "Verify environment configuration and installed runtime dependencies."
    ),
    ErrorCategory.CONTRACT: (
        "Check component compatibility or schema versions before retrying."
    ),
    ErrorCategory.INTERNAL: (
        "Check sanitized application diagnostics or retry with a smaller configuration."
    ),
}


def sanitize_ui_text(text: str | None) -> str:
    """Strip host paths, stack traces, secrets, and raw PII from UI-visible text."""
    if not text:
        return ""
    cleaned = _TRACEBACK_BLOCK_RE.sub("[trace redacted]", text)
    cleaned = _FILE_FRAME_RE.sub("[frame redacted]", cleaned)
    cleaned = _BEARER_RE.sub("Bearer [REDACTED]", cleaned)
    cleaned = _SECRET_PREFIX_RE.sub("[REDACTED_TOKEN]", cleaned)
    cleaned = _KEY_VALUE_SECRET_RE.sub(r"\1=[REDACTED]", cleaned)
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _SSN_RE.sub("[REDACTED_SSN]", cleaned)
    cleaned = _CARD_RE.sub("[REDACTED_CARD]", cleaned)
    cleaned = _WIN_PATH_RE.sub("[path]", cleaned)
    cleaned = _UNC_PATH_RE.sub("[path]", cleaned)
    cleaned = _POSIX_HOST_PATH_RE.sub("[path]", cleaned)
    return " ".join(cleaned.split())


def build_safe_error_view(
    error: ErrorInfo | None,
    *,
    fallback_message: str | None = None,
    override_guidance: str | None = None,
) -> ErrorViewModel | None:
    """Convert an F3 ErrorInfo into a redacted, actionable UI ErrorViewModel."""
    if error is None and not fallback_message:
        return None
    if error is None:
        return ErrorViewModel(
            code="UI.UNKNOWN_ERROR",
            category=ErrorCategory.INTERNAL.value,
            severity="error",
            message=sanitize_ui_text(fallback_message),
            retryable=False,
            recovery_guidance=override_guidance
            or _GUIDANCE_BY_CATEGORY[ErrorCategory.INTERNAL],
        )
    guidance = override_guidance or _GUIDANCE_BY_CATEGORY.get(
        error.category,
        _GUIDANCE_BY_CATEGORY[ErrorCategory.INTERNAL],
    )
    return ErrorViewModel(
        code=error.code,
        category=error.category.value,
        severity=error.severity.value,
        message=sanitize_ui_text(error.message) or "Operation failed.",
        retryable=bool(error.retryable),
        recovery_guidance=guidance,
    )
