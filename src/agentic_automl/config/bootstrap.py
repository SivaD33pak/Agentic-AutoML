"""Foundational application bootstrap ordering for Agentic AutoML (F1.4)."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from agentic_automl.config.errors import BootstrapError, FoundationError
from agentic_automl.config.logging import LOGGER_NAMESPACE, configure_logging
from agentic_automl.config.settings import (
    _UNSET,
    AppEnvironment,
    ComposedConfig,
    DomainSettingsBase,
    load_composed_settings,
)
from agentic_automl.config.workspace import ManagedWorkspace


@dataclass(frozen=True)
class ApplicationContext:
    """Validated foundational runtime context returned by F1 bootstrap."""

    environment: AppEnvironment
    config: ComposedConfig
    workspace: ManagedWorkspace
    logger: logging.Logger


def bootstrap_application(
    *,
    domain_models: Mapping[str, type[DomainSettingsBase]] | None = None,
    env_file: Path | str | None = _UNSET,
    environment: AppEnvironment | str | None = None,
    app_overrides: Mapping[str, Any] | None = None,
    domain_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    ensure_workspace_root: bool = True,
    log_stream: TextIO | None = None,
    logger_name: str = LOGGER_NAMESPACE,
) -> ApplicationContext:
    """Execute foundational F1 bootstrap in deterministic startup order:

    1. Identify environment and load/validate shared + domain settings.
    2. Resolve and validate the managed workspace root.
    3. Initialize safe application logging.
    4. Hand off an immutable ``ApplicationContext`` without running domain checks.
    """
    try:
        config = load_composed_settings(
            domain_models=domain_models,
            env_file=env_file,
            environment=environment,
            app_overrides=app_overrides,
            domain_overrides=domain_overrides,
        )
        workspace = ManagedWorkspace(config.app.workspace_root)
        if ensure_workspace_root:
            workspace.ensure_root()

        logger = configure_logging(
            config.app,
            workspace,
            stream=log_stream,
            logger_name=logger_name,
        )
        logger.info(
            "Foundational bootstrap completed (environment=%s, workspace_root=%s, domains=%s)",
            config.app.environment.value,
            workspace.root,
            sorted(config.domains.keys()),
        )
        return ApplicationContext(
            environment=config.app.environment,
            config=config,
            workspace=workspace,
            logger=logger,
        )
    except FoundationError:
        raise
    except Exception as exc:  # pragma: no cover - defensive boundary
        raise BootstrapError(f"Unexpected bootstrap failure: {exc}") from exc
