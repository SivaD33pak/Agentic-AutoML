"""Agentic AutoML — lightweight local-first multi-agent AutoML framework."""

from agentic_automl.config import (
    AppEnvironment,
    ApplicationContext,
    AppSettings,
    BootstrapError,
    ComposedConfig,
    ConfigurationError,
    DomainSettingsBase,
    FoundationError,
    LogFormat,
    LogLevel,
    ManagedWorkspace,
    SettingsRegistry,
    WorkspaceArea,
    WorkspacePathError,
    bootstrap_application,
    configure_logging,
    create_test_settings,
    load_app_settings,
    load_composed_settings,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AppEnvironment",
    "AppSettings",
    "ApplicationContext",
    "BootstrapError",
    "ComposedConfig",
    "ConfigurationError",
    "DomainSettingsBase",
    "FoundationError",
    "LogFormat",
    "LogLevel",
    "ManagedWorkspace",
    "SettingsRegistry",
    "WorkspaceArea",
    "WorkspacePathError",
    "bootstrap_application",
    "configure_logging",
    "create_test_settings",
    "load_app_settings",
    "load_composed_settings",
]
