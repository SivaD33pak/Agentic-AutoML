"""Tests for S2.4 — Reliability & Explainability Evidence Separation (XIV-139)."""

from __future__ import annotations

import pytest

from agentic_automl.contracts import DatasetReference
from agentic_automl.evaluation import (
    AssessmentStage,
    CalibrationReport,
    DiagnosticStatus,
    FeatureAttribution,
    PartitionKind,
    PerturbationOutcome,
    PerturbationSpec,
    ReliabilityAssessmentResult,
    RobustnessReport,
    ShapExplanationReport,
    StabilityReport,
)
from agentic_automl.pipelines import PipelineTaskType
from agentic_automl.ui import build_results_dashboard


@pytest.mark.unit
def test_s2_4_pre_vs_post_separation_caveats_and_unavailable_evidence() -> None:
    ds_ref = DatasetReference(
        dataset_id="ds_s24",
        dataset_version="v1",
        fingerprint_sha256="b" * 64,
        row_count=60,
        column_count=4,
    )
    pre = ReliabilityAssessmentResult(
        assessment_id="rel_pre_001",
        run_id="run_s24",
        candidate_id="cand_a",
        correlation_id="corr_s24",
        dataset_reference=ds_ref,
        pipeline_config_hash="c" * 64,
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        primary_metric="f1",
        stage=AssessmentStage.PRE_SELECTION,
        partition_used=PartitionKind.DEVELOPMENT_VALIDATION,
        overall_status=DiagnosticStatus.PASSED,
        robustness=RobustnessReport(
            status=DiagnosticStatus.PASSED,
            sample_rows=30,
            outcomes=(
                PerturbationOutcome(
                    spec=PerturbationSpec(
                        kind="gaussian_noise",
                        magnitude=0.05,
                        sample_rows=30,
                        random_seed=42,
                    ),
                    status=DiagnosticStatus.PASSED,
                    baseline_score=0.85,
                    perturbed_score=0.83,
                    metric_degradation=0.02,
                ),
            ),
            max_metric_degradation=0.02,
            limitations=("Tested only up to 5% Gaussian noise on validation sample.",),
        ),
        stability=StabilityReport(
            status=DiagnosticStatus.PASSED,
            repeatability_exact_match_rate=1.0,
            bootstrap_resamples=20,
            bootstrap_metric_mean=0.84,
            bootstrap_metric_std=0.02,
            sample_rows=30,
            random_seed=42,
        ),
        calibration=CalibrationReport(
            status=DiagnosticStatus.PASSED,
            applicable=True,
            brier_score=0.11,
            expected_calibration_error=0.04,
            sample_rows=30,
        ),
        limitations=("Pre-selection evidence evaluated on development/validation only.",),
    )

    post = ReliabilityAssessmentResult(
        assessment_id="rel_post_001",
        run_id="run_s24",
        candidate_id="cand_a",
        correlation_id="corr_s24",
        dataset_reference=ds_ref,
        pipeline_config_hash="c" * 64,
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        primary_metric="f1",
        stage=AssessmentStage.POST_SELECTION,
        partition_used=PartitionKind.DEVELOPMENT_VALIDATION,
        selection_record_id="sel_s24",
        overall_status=DiagnosticStatus.PASSED,
        shap_explanations=ShapExplanationReport(
            status=DiagnosticStatus.PASSED,
            applicable=True,
            explainer_type="TreeExplainer",
            background_sample_count=20,
            explained_sample_count=20,
            global_importance=(
                FeatureAttribution(feature_name="f1", importance_or_value=0.42),
                FeatureAttribution(feature_name="f2", importance_or_value=0.18),
            ),
            random_seed=42,
        ),
        caveats=("SHAP reflects local model associations, not causal effects.",),
    )

    view = build_results_dashboard(
        run_id="run_s24",
        reliability_results=[pre, post],
    )
    re_sec = view.reliability_explainability
    assert len(re_sec.pre_selection_evidence) == 1
    assert len(re_sec.post_selection_evidence) == 1
    assert re_sec.pre_selection_evidence[0].stage == "pre_selection"
    assert re_sec.post_selection_evidence[0].stage == "post_selection"
    assert len(re_sec.shap_global_features) == 2
    assert re_sec.shap_caveat is not None
    assert "causality" in re_sec.shap_caveat.lower()
    assert any("development/validation" in lim for lim in re_sec.limitations)

    # Empty reliability outputs handled honestly without inventing explanations
    empty_view = build_results_dashboard(run_id="run_s24_empty", reliability_results=[])
    assert empty_view.reliability_explainability.pre_selection_evidence == ()
    assert empty_view.reliability_explainability.shap_global_features == ()
    assert len(empty_view.reliability_explainability.availability_notices) >= 1
