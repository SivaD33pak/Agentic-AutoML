"""Tests for A4.1 — Experiment Outcome Intake & Failure Diagnosis (XIV-60)."""

from __future__ import annotations

import pytest

from agentic_automl.agents import (
    AgentError,
    AgentErrorCode,
    ExperimentOutcomeInput,
    FailureClass,
    OutcomeDiagnoser,
)
from agentic_automl.contracts import DatasetReference, ErrorCategory, ErrorInfo
from agentic_automl.hpo import (
    CandidateSearchSpace,
    HPOBudget,
    HPOSummaryResult,
    PrunerKind,
    SamplerKind,
)
from agentic_automl.pipelines import (
    ColumnGroupSpec,
    EstimatorSpec,
    PipelineSpecification,
    PipelineTaskType,
)
from agentic_automl.sandbox import ExecutionOutcomeStatus, SandboxExecutionResult
from agentic_automl.training import (
    CandidateExecutionEnvelope,
    MetricDirection,
    MetricIdentity,
    MetricScoreSet,
    PartitionLabel,
    SplitStrategyKind,
    TrainingDiagnostics,
    TrainingJobStatus,
    TrainingResult,
)


def _base_outcome(**overrides) -> ExperimentOutcomeInput:
    data = {
        "run_id": "run_a41_001",
        "correlation_id": "corr_a41_001",
        "candidate_id": "cand_a41_001",
        "plan_id": "plan_a41_001",
        "experiment_id": "exp_a41_001",
        "source_domain": "M1",
        "training_status": TrainingJobStatus.SUCCEEDED,
        "sandbox_status": ExecutionOutcomeStatus.SUCCEEDED,
        "estimator_id": "clf_random_forest",
        "pipeline_config_hash": "a" * 64,
        "primary_metric_name": "f1",
        "primary_score": 0.84,
        "train_primary_score": 0.88,
        "overfit_gap": 0.04,
        "overfit_warning": False,
        "poor_performance": False,
    }
    data.update(overrides)
    return ExperimentOutcomeInput(**data)


@pytest.mark.unit
def test_outcome_diagnoser_taxonomy_and_evidence_validity() -> None:
    diagnoser = OutcomeDiagnoser()

    healthy = diagnoser.diagnose(_base_outcome())
    assert healthy.failure_class == FailureClass.NONE_HEALTHY
    assert healthy.evaluation_evidence_valid is True
    assert healthy.failure_signature is None

    # Invalid/missing metric even with SUCCEEDED status must be flagged non-authoritative.
    invalid_ev = diagnoser.diagnose(_base_outcome(primary_score=None))
    assert invalid_ev.evaluation_evidence_valid is False
    assert invalid_ev.failure_class == FailureClass.INCOMPLETE_OR_INVALID_EVIDENCE

    # Overfitting detection from valid metrics.
    overfit = diagnoser.diagnose(
        _base_outcome(
            overfit_warning=True,
            overfit_gap=0.25,
            train_primary_score=0.99,
            primary_score=0.74,
        )
    )
    assert overfit.evaluation_evidence_valid is True
    assert overfit.failure_class == FailureClass.OVERFITTING_DETECTED
    assert overfit.failure_signature is not None

    # Transient sandbox infrastructure failure.
    infra = diagnoser.diagnose(
        _base_outcome(
            training_status=TrainingJobStatus.FIT_FAILED,
            sandbox_status=ExecutionOutcomeStatus.INFRASTRUCTURE_FAILED,
            primary_score=None,
            error=ErrorInfo(
                code="P4.SANDBOX_INFRASTRUCTURE_FAILED",
                category=ErrorCategory.PROVIDER,
                message="Docker daemon unreachable",
            ),
        )
    )
    assert infra.failure_class == FailureClass.TRANSIENT_INFRASTRUCTURE
    assert infra.is_transient_infrastructure is True
    assert infra.evaluation_evidence_valid is False

    # Unsupported outcome version fails safely.
    with pytest.raises(AgentError) as ver_exc:
        diagnoser.diagnose(_base_outcome(outcome_version="9.0"))
    assert ver_exc.value.error_info.code == AgentErrorCode.UNSUPPORTED_OUTCOME_VERSION.value


@pytest.mark.unit
def test_from_training_envelope_and_hpo_summary_factories() -> None:
    ds_ref = DatasetReference(dataset_id="ds_1", dataset_version="v1", fingerprint_sha256="b" * 64)
    metric_id = MetricIdentity(
        metric_name="f1",
        direction=MetricDirection.MAXIMIZE,
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        validation_protocol=SplitStrategyKind.STRATIFIED_KFOLD,
        split_id="c" * 64,
        dataset_version="v1",
        pipeline_config_hash="d" * 64,
        partition_label=PartitionLabel.VALIDATION,
    )
    tr = TrainingResult(
        run_id="run_fac_001",
        experiment_id="exp_fac_001",
        candidate_id="cand_fac_001",
        correlation_id="corr_fac_001",
        status=TrainingJobStatus.SUCCEEDED_POOR_PERFORMANCE,
        dataset_reference=ds_ref,
        target_column="y",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        pipeline_spec_version="1.0",
        registry_version="p1-1.0",
        pipeline_config_hash="d" * 64,
        estimator_id="clf_logistic_regression",
        metric_identity=metric_id,
        validation_metrics=MetricScoreSet(primary_metric_name="f1", primary_score=0.35),
        diagnostics=TrainingDiagnostics(poor_performance=True, poor_performance_reason="Low f1"),
        random_seed=42,
        duration_seconds=0.5,
    )
    sbx = SandboxExecutionResult(
        run_id="run_fac_001",
        candidate_id="cand_fac_001",
        correlation_id="corr_fac_001",
        status=ExecutionOutcomeStatus.SUCCEEDED,
    )
    env = CandidateExecutionEnvelope(training_result=tr, sandbox_result=sbx)
    out_m1 = ExperimentOutcomeInput.from_training_envelope(env, plan_id="plan_fac_001")
    assert out_m1.source_domain == "M1"
    assert out_m1.poor_performance is True

    spec = PipelineSpecification(
        candidate_id="cand_fac_001",
        dataset_reference=ds_ref,
        target_column="y",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        columns=ColumnGroupSpec(numerical_columns=("x1",)),
        estimator=EstimatorSpec(component_id="clf_logistic_regression"),
    )
    hpo_sum = HPOSummaryResult(
        study_name="study_1",
        run_id="run_fac_001",
        experiment_id="exp_fac_001",
        base_candidate_id="cand_fac_001",
        correlation_id="corr_fac_001",
        dataset_reference=ds_ref,
        estimator_id="clf_logistic_regression",
        primary_metric="f1",
        direction=MetricDirection.MAXIMIZE,
        sampler=SamplerKind.TPE,
        pruner_requested=PrunerKind.NONE,
        random_seed=42,
        search_space=CandidateSearchSpace(
            base_candidate_id="cand_fac_001",
            estimator_id="clf_logistic_regression",
            registry_version="p1-1.0",
        ),
        total_trials_run=1,
        best_training_result=tr,
        best_objective_value=0.35,
        best_pipeline_spec=spec,
        budget_requested=HPOBudget(),
    )
    out_m2 = ExperimentOutcomeInput.from_hpo_summary(hpo_sum, plan_id="plan_fac_001")
    assert out_m2.source_domain == "M2"
    assert out_m2.primary_score == 0.35
