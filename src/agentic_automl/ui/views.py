"""S1, S2 & S3.4 Modular Streamlit views (presentation only, zero backend ownership)."""

from __future__ import annotations

import uuid

import pandas as pd
import streamlit as st

from agentic_automl.artifacts import ArtifactError
from agentic_automl.data import DuplicateResolutionAction, DuplicateResolutionChoice
from agentic_automl.ui.backend import RunProgressTracker, WorkspaceBackendService
from agentic_automl.ui.sanitization import build_safe_error_view, sanitize_ui_text
from agentic_automl.ui.schemas import (
    CancellationRequestStatus,
    ResultsDashboardView,
    TaskSubmissionDraft,
)


def _get_tracker() -> RunProgressTracker:
    tracker = st.session_state.get("_progress_tracker")
    if not isinstance(tracker, RunProgressTracker):
        tracker = RunProgressTracker()
        st.session_state["_progress_tracker"] = tracker
    return tracker


def render_workspace_page(backend: WorkspaceBackendService) -> None:
    """S1.1 Workspace: D1 CSV intake, target/task config, budget visibility & run launch."""
    st.header("AutoML Workspace & Task Submission")
    st.info(
        "Local-first MVP: tabular CSV supervised classification and regression only. "
        "Raw dataset rows and protected PII mappings never leave local storage."
    )

    budget = backend.get_budget_visibility()
    with st.expander("Configured Execution Limits & Resource Bounds (A1 / P4)", expanded=False):
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Max Candidates", budget.max_candidates)
        b2.metric("Max Experiments", budget.max_total_experiments)
        b3.metric("Run Timeout (s)", f"{budget.run_timeout_seconds:.0f}")
        b4.metric("Sandbox RAM (MB)", budget.memory_mb)

    st.subheader("1. Upload or Select CSV Dataset (D1)")
    uploaded = st.file_uploader("Upload tabular CSV file", type=["csv"], key="ws_csv_upload")
    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        try:
            intake = backend.ingest_uploaded_csv(raw_bytes, filename=uploaded.name)
            if intake.accepted and intake.version_record is not None:
                st.success(
                    f"Dataset accepted: {intake.version_record.dataset_id} "
                    f"({intake.version_record.version_id})"
                )
                st.session_state["ws_selected_dataset_id"] = intake.version_record.dataset_id
                st.session_state["ws_selected_version_id"] = intake.version_record.version_id
            elif intake.needs_confirmation:
                st.warning(
                    "D1 detected duplicate or parsing ambiguity: "
                    + ", ".join(a.value for a in intake.ambiguities)
                )
                if (
                    intake.matched_dataset_id
                    and intake.matched_version_id
                    and st.button("Reuse Existing Matched Dataset Version", key="ws_reuse_btn")
                ):
                        reused = backend.ingest_uploaded_csv(
                            raw_bytes,
                            filename=uploaded.name,
                            duplicate_choice=DuplicateResolutionChoice(
                                action=DuplicateResolutionAction.REUSE_EXISTING,
                                target_dataset_id=intake.matched_dataset_id,
                                target_version_id=intake.matched_version_id,
                            ),
                        )
                        if reused.accepted and reused.version_record is not None:
                            st.session_state["ws_selected_dataset_id"] = (
                                reused.version_record.dataset_id
                            )
                            st.session_state["ws_selected_version_id"] = (
                                reused.version_record.version_id
                            )
                            st.success("Reused existing D1 dataset version.")
            elif intake.error is not None:
                err_vm = build_safe_error_view(intake.error)
                if err_vm is not None:
                    st.error(f"{err_vm.code}: {err_vm.message}")
        except Exception as exc:  # noqa: BLE001
            st.error(sanitize_ui_text(f"Upload failed: {type(exc).__name__}: {exc}"))

    datasets = backend.list_available_datasets()
    if not datasets:
        st.warning("No available D1 datasets yet. Upload a CSV file above to begin.")
        return

    ds_options = {f"{ds.name} ({ds.dataset_id})": ds for ds in datasets}
    ds_labels = list(ds_options.keys())
    selected_ds_label = st.selectbox("Managed Dataset", ds_labels, key="ws_dataset_select")
    selected_ds = ds_options[selected_ds_label]
    avail_versions = [v for v in selected_ds.versions if v.lifecycle_state.value == "available"]
    ver_ids = [v.version_id for v in avail_versions]
    selected_ver_id = st.selectbox("Dataset Version", ver_ids, key="ws_version_select")
    cols = list(backend.get_dataset_columns(selected_ds.dataset_id, selected_ver_id))

    st.subheader("2. Configure Objective & Target (D1 Contract)")
    objective = st.text_area(
        "ML Objective",
        value="Classify target column accurately on tabular features.",
        key="ws_objective_input",
    )
    target_col = st.selectbox("Target Column", cols, index=len(cols) - 1, key="ws_target_select")
    target_confirmed = st.checkbox(
        "Confirm target column for supervised training",
        value=True,
        key="ws_target_confirm",
    )
    task_hint_opt = st.selectbox(
        "Task Type Confirmation",
        ["auto", "classification", "regression"],
        key="ws_task_hint_select",
    )
    metric_pref = st.text_input(
        "Optional Primary Metric Preference (e.g. f1, accuracy, rmse, r2)",
        value="",
        key="ws_metric_input",
    )

    c1, c2, c3 = st.columns(3)
    enable_hpo = c1.checkbox("Enable Optuna HPO (M2)", value=False, key="ws_enable_hpo")
    run_final_test = c2.checkbox(
        "Evaluate Final Test after M3 Selection", value=False, key="ws_final_test"
    )
    pkg_artifact = c3.checkbox(
        "Package Final Model Artifact (S3)", value=True, key="ws_package_s3"
    )

    draft = TaskSubmissionDraft(
        dataset_id=selected_ds.dataset_id,
        version_id=selected_ver_id,
        objective_original=objective,
        target_column=target_col,
        target_confirmed_by_user=target_confirmed,
        task_hint_override=None if task_hint_opt == "auto" else task_hint_opt,
        metric_preference=metric_pref or None,
        enable_hpo=enable_hpo,
        run_final_test=run_final_test,
        package_final_artifact=pkg_artifact,
    )

    validation = backend.validate_and_normalize_task(draft)
    if validation.valid:
        st.success(
            f"D1 Validation Passed | task_hint={validation.task_hint} | "
            f"target={validation.target_column} | rows={validation.row_count} | "
            f"cols={validation.column_count}"
        )
    elif validation.error is not None:
        st.error(
            f"D1 Validation Error ({validation.error.code}): {validation.error.message}\n"
            f"Guidance: {validation.error.recovery_guidance}"
        )

    if "_submit_idem_key" not in st.session_state:
        st.session_state["_submit_idem_key"] = f"idem_{uuid.uuid4().hex[:12]}"

    if st.button("Start AutoML Run", disabled=not validation.valid, key="ws_submit_btn"):
        try:
            receipt = backend.submit_run(
                draft,
                idempotency_key=st.session_state["_submit_idem_key"],
                run_in_background=True,
            )
            st.session_state["selected_run_id"] = receipt.run_id
            st.session_state["_submit_idem_key"] = f"idem_{uuid.uuid4().hex[:12]}"
            st.success(
                f"Submitted Run `{receipt.run_id}` (Request `{receipt.request_id}`, "
                f"State `{receipt.initial_state}`)"
            )
        except Exception as exc:  # noqa: BLE001
            st.error(sanitize_ui_text(f"Submission rejected: {exc}"))


def render_run_monitor_page(backend: WorkspaceBackendService) -> None:
    """S1.2 & S1.3 Authoritative run status, bounded refresh, cancellation, and error views."""
    st.header("Active Run Monitor & Controls")
    run_id = st.text_input(
        "Run Identifier",
        value=str(st.session_state.get("selected_run_id") or ""),
        key="mon_run_id_input",
    ).strip()
    if not run_id:
        st.info("Submit a run in Workspace or select a run from Run History.")
        return
    st.session_state["selected_run_id"] = run_id

    c_ref, c_can = st.columns([1, 1])
    c_ref.button("Refresh Authoritative Status", key="mon_refresh_btn")
    if c_can.button("Request Cancellation", key="mon_cancel_btn"):
        res = backend.request_cancellation(run_id)
        if res.status == CancellationRequestStatus.CONFIRMED_CANCELLED:
            st.warning(res.message)
        elif res.status == CancellationRequestStatus.ACCEPTED_PENDING:
            st.info(res.message)
        else:
            st.error(res.message)

    status = backend.get_run_status(run_id, tracker=_get_tracker())
    if not status.service_available:
        st.warning(status.progress_message)
    if status.error_view is not None:
        st.error(
            f"{status.error_view.code} ({status.error_view.category}): "
            f"{status.error_view.message}\nGuidance: {status.error_view.recovery_guidance}"
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Authoritative State", status.state)
    m2.metric("State Version", status.state_version)
    m3.metric("Cancellation", status.cancellation_status)
    m4.metric("Packaging (S3)", status.packaging_status or "not_started")

    if status.progress_available:
        st.caption(status.progress_message)
    else:
        st.info("Progress updates unavailable — displaying authoritative A1 state only.")

    if status.packaging_error_view is not None:
        st.warning(
            f"Separate S3 Packaging Issue ({status.packaging_error_view.code}): "
            f"{status.packaging_error_view.message}"
        )

    if status.warnings:
        with st.expander("Warnings", expanded=True):
            for w in status.warnings:
                st.warning(w)

    if status.candidates:
        st.subheader("Candidates (A1 Authoritative)")
        cand_df = pd.DataFrame(
            [
                {
                    "candidate_id": c.candidate_id,
                    "estimator_id": c.estimator_id or "unavailable",
                    "state": c.state,
                    "primary_score": c.primary_score,
                }
                for c in status.candidates
            ]
        )
        st.dataframe(cand_df, use_container_width=True)

    if status.events:
        st.subheader("Authoritative Workflow Events")
        ev_df = pd.DataFrame(
            [
                {
                    "occurred_at": e.occurred_at.isoformat(),
                    "producer": e.producer,
                    "event_type": e.event_type,
                    "summary": e.summary,
                }
                for e in status.events
            ]
        )
        st.dataframe(ev_df, use_container_width=True)


def render_history_page(backend: WorkspaceBackendService) -> None:
    """S1.4 E1-backed run history and stable reference navigation."""
    st.header("Experiment Run History (E1)")
    status_filter = st.selectbox(
        "Filter by Authoritative State",
        ["All", "COMPLETED", "COMPLETED_WITH_WARNINGS", "FAILED", "CANCELLED", "TIMED_OUT"],
        key="hist_status_filter",
    )
    page = backend.list_run_history(
        status=None if status_filter == "All" else status_filter,
        offset=int(st.session_state.get("hist_offset", 0)),
    )
    if not page.service_available and page.error_view is not None:
        st.error(f"E1 History Unavailable: {page.error_view.message}")
        return
    if not page.rows:
        st.info("No persisted experiment runs recorded in E1 yet.")
        return

    st.caption(f"Showing {len(page.rows)} of {page.total_count} runs")
    df = pd.DataFrame(
        [
            {
                "run_id": r.run_id,
                "status": r.lifecycle_status,
                "task_type": r.task_type,
                "dataset": f"{r.dataset_id} ({r.dataset_version})"
                + ("" if r.dataset_reference_available else " [deleted]"),
                "metric": r.primary_metric or "unavailable",
                "selected_candidate": r.selected_candidate_id or "none",
                "results": r.navigation.results_available,
                "report": r.navigation.report_available,
                "artifact": r.navigation.artifact_available,
            }
            for r in page.rows
        ]
    )
    st.dataframe(df, use_container_width=True)

    run_ids = [r.run_id for r in page.rows]
    chosen = st.selectbox("Select Run for Navigation", run_ids, key="hist_run_select")
    b1, b2, b3 = st.columns(3)
    if b1.button("Open Results Dashboard", key="hist_go_results"):
        st.session_state["selected_run_id"] = chosen
        st.session_state["nav_page"] = "Results Dashboard"
    if b2.button("Open Model Artifacts", key="hist_go_artifacts"):
        st.session_state["selected_run_id"] = chosen
        st.session_state["nav_page"] = "Model Artifacts"
    if b3.button("Open Active Monitor", key="hist_go_monitor"):
        st.session_state["selected_run_id"] = chosen
        st.session_state["nav_page"] = "Active Run Monitor"


def render_results_dashboard_page(backend: WorkspaceBackendService) -> None:
    """S2.1–S2.4 Five-section authoritative results dashboard."""
    st.header("Results Dashboard (S2)")
    run_id = st.text_input(
        "Run Identifier",
        value=str(st.session_state.get("selected_run_id") or ""),
        key="res_run_id_input",
    ).strip()
    if not run_id:
        st.info("Select a run from Run History or submit a new run in Workspace.")
        return
    st.session_state["selected_run_id"] = run_id

    view: ResultsDashboardView = backend.get_results_dashboard(run_id)
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1. Run Summary",
            "2. Model Performance",
            "3. Candidate Comparison",
            "4. HPO & History",
            "5. Reliability & Explainability",
        ]
    )

    with tab1:
        rs = view.run_summary
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Run State", rs.authoritative_state)
        c2.metric("Task Type", rs.task_type or "unavailable")
        c3.metric("Selected Candidate", rs.selected_candidate_id or "none")
        c4.metric("S3 Packaging", rs.packaging_status or "not_packaged")
        if rs.objective_sanitized:
            st.write(f"**Objective:** {rs.objective_sanitized}")
        if rs.dataset_id:
            ds_note = "" if rs.dataset_available else " (dataset deleted; history preserved)"
            st.write(
                f"**Dataset:** `{rs.dataset_id}` `{rs.dataset_version}`{ds_note} | "
                f"rows={rs.dataset_row_count}, cols={rs.dataset_column_count}"
            )
        if rs.packaging_error is not None:
            st.warning(
                f"Packaging Failure ({rs.packaging_error.code}): {rs.packaging_error.message}"
            )
        if rs.warnings:
            for w in rs.warnings:
                st.warning(w)
        html_rep, json_rep = backend.get_report_content(run_id)
        if html_rep is not None:
            st.download_button(
                "Download M5 HTML Report",
                data=html_rep.encode("utf-8"),
                file_name=f"{run_id}_report.html",
                mime="text/html",
                key="res_dl_html",
            )
        if json_rep is not None:
            st.download_button(
                "Download M5 JSON Report",
                data=json_rep.encode("utf-8"),
                file_name=f"{run_id}_report.json",
                mime="application/json",
                key="res_dl_json",
            )

    with tab2:
        mp = view.model_performance
        st.caption(mp.final_test_notice)
        st.subheader("Development / Validation Metrics")
        if mp.dev_validation_metrics:
            st.dataframe(
                pd.DataFrame([m.model_dump(mode="json") for m in mp.dev_validation_metrics]),
                use_container_width=True,
            )
        else:
            st.info("No development/validation metrics recorded.")

        if mp.fold_chart_rows:
            st.subheader("Fold-by-Fold Validation vs Training Score")
            fold_df = pd.DataFrame(mp.fold_chart_rows).set_index("fold")
            st.bar_chart(fold_df[["train_score", "validation_score"]])

        if mp.final_test_authorized and mp.final_test_metrics:
            st.subheader("Authorized Final-Test Metrics (Untouched Test Partition)")
            st.dataframe(
                pd.DataFrame([m.model_dump(mode="json") for m in mp.final_test_metrics]),
                use_container_width=True,
            )
        if mp.per_class_rows:
            st.subheader("Per-Class Metrics")
            st.dataframe(pd.DataFrame(mp.per_class_rows), use_container_width=True)
        for notice in mp.unsupported_visual_notices:
            st.caption(notice)

    with tab3:
        cc = view.candidate_comparison
        st.caption(cc.final_test_separation_notice)
        if cc.selection_rationale:
            st.info(f"M3 Selection Rationale: {cc.selection_rationale}")
        if cc.comparable_candidates:
            comp_df = pd.DataFrame([c.model_dump(mode="json") for c in cc.comparable_candidates])
            st.dataframe(comp_df, use_container_width=True)
            st.bar_chart(comp_df.set_index("candidate_id")["primary_score"])
        else:
            st.info("No protocol-compatible comparable candidates recorded.")
        if cc.excluded_or_incomparable_candidates:
            st.subheader("Excluded or Incomparable Candidates")
            st.dataframe(
                pd.DataFrame(
                    [c.model_dump(mode="json") for c in cc.excluded_or_incomparable_candidates]
                ),
                use_container_width=True,
            )

    with tab4:
        hh = view.hpo_history
        if hh.recorded_budget_summary:
            st.caption(f"Recorded HPO Budget: {hh.recorded_budget_summary}")
        if hh.trials_page:
            st.dataframe(
                pd.DataFrame([t.model_dump(mode="json") for t in hh.trials_page]),
                use_container_width=True,
            )
            if hh.objective_trajectory_points:
                traj_df = pd.DataFrame(hh.objective_trajectory_points).set_index(
                    "trial_number"
                )
                st.line_chart(traj_df["objective_value"])
        else:
            st.info("No HPO trials recorded.")
        for notice in hh.missing_data_notices:
            st.caption(notice)
        if hh.experiment_events:
            st.subheader("Experiment Event Lineage")
            st.dataframe(
                pd.DataFrame([e.model_dump(mode="json") for e in hh.experiment_events]),
                use_container_width=True,
            )

    with tab5:
        re_sec = view.reliability_explainability
        st.subheader("Pre-Selection Reliability Evidence (Development/Validation)")
        if re_sec.pre_selection_evidence:
            st.dataframe(
                pd.DataFrame([c.model_dump(mode="json") for c in re_sec.pre_selection_evidence]),
                use_container_width=True,
            )
        else:
            st.info("No pre-selection M4 reliability evidence recorded.")

        st.subheader("Post-Selection Explainability & Diagnostics")
        if re_sec.post_selection_evidence:
            st.dataframe(
                pd.DataFrame([c.model_dump(mode="json") for c in re_sec.post_selection_evidence]),
                use_container_width=True,
            )
        if re_sec.shap_global_features:
            if re_sec.shap_caveat:
                st.warning(re_sec.shap_caveat)
            shap_df = pd.DataFrame(re_sec.shap_global_features).set_index("feature_name")
            st.bar_chart(shap_df["importance"])
        for notice in re_sec.availability_notices:
            st.caption(notice)
        for lim in re_sec.limitations:
            st.caption(f"Limitation: {lim}")


def render_artifact_page(backend: WorkspaceBackendService) -> None:
    """S3.4 Authoritative model artifact discovery, manifest view & verified export."""
    st.header("Model & Pipeline Artifacts (S3)")
    run_id = st.text_input(
        "Run Identifier",
        value=str(st.session_state.get("selected_run_id") or ""),
        key="art_run_id_input",
    ).strip()
    if not run_id:
        st.info("Select a run from Run History to inspect and download its verified S3 artifact.")
        return
    st.session_state["selected_run_id"] = run_id

    artifacts = backend.list_run_artifacts(run_id)
    if not artifacts:
        st.info("No packaged S3 artifacts found for this run.")
        return

    for summary in artifacts:
        with st.container():
            st.subheader(
                f"Artifact `{summary.artifact_id}` (v{summary.artifact_version}) — "
                f"{summary.lifecycle_state.value}"
            )
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Verified", "Yes" if summary.verified else "No")
            c2.metric("Model Family", summary.model_family)
            c3.metric("Estimator", summary.estimator_id)
            c4.metric("Size (bytes)", summary.pipeline_size_bytes)
            st.caption(
                f"SHA-256: `{summary.checksum_sha256[:16]}...` | "
                f"Experiment: `{summary.experiment_id}` | Candidate: `{summary.candidate_id}`"
            )
            if summary.unavailable_provenance_fields:
                st.caption(
                    "Unavailable provenance fields (not fabricated): "
                    + ", ".join(summary.unavailable_provenance_fields)
                )
            if summary.verification_error is not None:
                err_vm = build_safe_error_view(summary.verification_error)
                if err_vm is not None:
                    st.error(f"{err_vm.code}: {err_vm.message}")

            if summary.verified:
                try:
                    bundle = backend.export_verified_artifact(summary.artifact_id)
                    st.download_button(
                        label=f"Download Verified Package ({bundle.filename})",
                        data=bundle.zip_bytes,
                        file_name=bundle.filename,
                        mime="application/zip",
                        key=f"art_dl_{summary.artifact_id}",
                    )
                except ArtifactError as exc:
                    err_vm = build_safe_error_view(exc.error_info)
                    if err_vm is not None:
                        st.error(f"Export Blocked ({err_vm.code}): {err_vm.message}")
            else:
                st.warning(
                    "Download disabled: unverified or corrupted artifacts cannot be exported "
                    "through S3."
                )
