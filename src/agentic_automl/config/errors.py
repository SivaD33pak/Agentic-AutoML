"""Foundation-level exception hierarchy for Agentic AutoML (F1)."""

from __future__ import annotations

from collections.abc import Sequence


class FoundationError(Exception):
    """Base exception for F1 repository, configuration, workspace, and bootstrap errors."""


class ConfigurationError(FoundationError):
    """Raised when shared or domain-owned configuration is invalid or violates policy."""

    def __init__(self, message: str, *, issues: Sequence[str] = ()) -> None:
        self.issues: tuple[str, ...] = tuple(issues)
        if self.issues:
            details = "; ".join(self.issues)
            full_message = f"{message}: {details}"
        else:
            full_message = message
        super().__init__(full_message)


class WorkspacePathError(FoundationError):
    """Raised when a workspace root or relative path fails validation."""


class BootstrapError(FoundationError):
    """Raised when foundational application bootstrap cannot complete."""
