"""S1/S2 Main Streamlit application entrypoint for Agentic AutoML."""

from __future__ import annotations

import os
from collections.abc import Callable

import streamlit as st

from agentic_automl.config import ManagedWorkspace, load_app_settings
from agentic_automl.ui.backend import WorkspaceBackendService
from agentic_automl.ui.views import (
    render_artifact_page,
    render_history_page,
    render_results_dashboard_page,
    render_run_monitor_page,
    render_workspace_page,
)

PAGES = (
    "Workspace & Submit",
    "Active Run Monitor",
    "Run History",
    "Results Dashboard",
    "Model Artifacts",
)


def create_default_backend() -> WorkspaceBackendService:
    """Create a local-first WorkspaceBackendService from F1 settings."""
    env_root = os.environ.get("AGENTIC_AUTOML_WORKSPACE_ROOT")
    if env_root:
        workspace = ManagedWorkspace(env_root)
    else:
        settings = load_app_settings()
        workspace = ManagedWorkspace(settings.workspace_root)
    workspace.ensure_root()
    return WorkspaceBackendService(workspace)


def run_streamlit_app(
    backend_factory: Callable[[], WorkspaceBackendService] = create_default_backend,
) -> None:
    """Render the multi-page local Streamlit workspace & results dashboard."""
    st.set_page_config(page_title="Agentic AutoML", layout="wide")
    st.title("Agentic AutoML — Local Workspace & Results")

    backend = st.session_state.get("_backend_service")
    if not isinstance(backend, WorkspaceBackendService):
        backend = backend_factory()
        st.session_state["_backend_service"] = backend

    default_page = st.session_state.get("nav_page", PAGES[0])
    idx = PAGES.index(default_page) if default_page in PAGES else 0
    selected_page = st.sidebar.radio("Navigation", PAGES, index=idx, key="sidebar_nav_radio")
    st.session_state["nav_page"] = selected_page

    active_run = st.session_state.get("selected_run_id")
    if active_run:
        st.sidebar.caption(f"Selected Run: `{active_run}`")

    if selected_page == "Workspace & Submit":
        render_workspace_page(backend)
    elif selected_page == "Active Run Monitor":
        render_run_monitor_page(backend)
    elif selected_page == "Run History":
        render_history_page(backend)
    elif selected_page == "Results Dashboard":
        render_results_dashboard_page(backend)
    elif selected_page == "Model Artifacts":
        render_artifact_page(backend)


if __name__ == "__main__":
    run_streamlit_app()
