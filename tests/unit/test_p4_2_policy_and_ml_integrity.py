"""Tests for P4.2 — Security policy, ML integrity, output sanitization & settings (XIV-81)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from agentic_automl.config import ManagedWorkspace
from agentic_automl.data import (
    DatasetManager,
    DatasetProfiler,
    SupportedTaskHint,
    TaskAnalyzer,
    build_normalized_request,
)
from agentic_automl.pipelines import (
    ColumnGroupSpec,
    EstimatorSpec,
    PipelineSpecification,
    PipelineTaskType,
    PreprocessingSpec,
    StepSpec,
)
from agentic_automl.sandbox import (
    DOCKER_LIMITATIONS_NOTICE,
    SandboxExecutionPolicy,
    SandboxExecutionRequest,
    SandboxMount,
    SandboxSettings,
    TrainingContextReference,
    sanitize_sandbox_output,
    validate_execution_policy,
    validate_ml_integrity,
)


@pytest.mark.unit
def test_sandbox_settings_enforces_network_none_and_non_root_and_extra_ignore() -> None:
    cfg = SandboxSettings(unrelated_env_key="ignored")  # type: ignore[call-arg]
    assert cfg.network_mode == "none"
    assert "not an absolute security boundary" in DOCKER_LIMITATIONS_NOTICE.lower()

    with pytest.raises(ValidationError):
        SandboxSettings(network_mode="bridge")
    with pytest.raises(ValidationError):
        SandboxSettings(non_root_user="root")


@pytest.mark.unit
def test_policy_and_ml_integrity_reject_network_mounts_secrets_and_leakage(
    isolated_workspace: ManagedWorkspace,
    synthetic_classification_csv: Path,
) -> None:
    manager = DatasetManager(isolated_workspace)
    ver = manager.ingest_local_path(synthetic_classification_csv).version_record
    assert ver is not None
    profile = DatasetProfiler().profile_dataset(
        manager, dataset_id=ver.dataset_id, version_id=ver.version_id, target_column="churn"
    )
    req = build_normalized_request(
        request_id="req_p4_2",
        version_record=ver,
        objective_original="Predict binary churn classification",
        target_column="churn",
        target_confirmed_by_user=True,
        task_hint_override=SupportedTaskHint.CLASSIFICATION,
    )
    task = TaskAnalyzer().assess(req, profile)
    spec = PipelineSpecification(
        candidate_id="cand_p4_2",
        dataset_reference=ver.to_f3_reference(),
        target_column="churn",
        task_type=PipelineTaskType.BINARY_CLASSIFICATION,
        columns=ColumnGroupSpec(
            numerical_columns=("tenure_months", "monthly_spend"),
            categorical_columns=("plan_tier", "region"),
        ),
        preprocessing=PreprocessingSpec(
            enabled=True,
            numerical_steps=(StepSpec(component_id="num_imputer_mean"),),
            categorical_steps=(StepSpec(component_id="encoder_onehot"),),
        ),
        estimator=EstimatorSpec(component_id="clf_logistic_regression"),
    )
    settings = SandboxSettings()
    base_req = SandboxExecutionRequest(
        run_id="run_p4_2",
        candidate_id="cand_p4_2",
        correlation_id="corr_p4_2",
        spec=spec,
        dataset_profile=profile,
        task_assessment=task,
        dataset_relative_path=ver.storage_locator,
        training_context=TrainingContextReference(
            target_column="churn",
            task_type=PipelineTaskType.BINARY_CLASSIFICATION,
            evaluation_metric="f1",
        ),
        policy=SandboxExecutionPolicy(image=settings.approved_image),
    )

    assert validate_execution_policy(
        base_req, workspace=isolated_workspace, settings=settings
    ).allowed
    ml_ok = validate_ml_integrity(
        spec, dataset_profile=profile, task_assessment=task, request=base_req
    )
    assert all(c.passed for c in ml_ok)

    # Reject bad policies: network enabled, unapproved image, Docker socket, mapping, secret env.
    for bad_policy in (
        SandboxExecutionPolicy(image=settings.approved_image, network_disabled=False),
        SandboxExecutionPolicy(image="unapproved/evil:latest"),
        SandboxExecutionPolicy(image=settings.approved_image, allow_docker_socket=True),
        SandboxExecutionPolicy(image=settings.approved_image, allow_dynamic_installs=True),
        SandboxExecutionPolicy(
            image=settings.approved_image,
            mounts=(
                SandboxMount(
                    host_relative_path="privacy/mappings/m.json",
                    container_path="/mnt/m",
                ),
            ),
        ),
        SandboxExecutionPolicy(
            image=settings.approved_image,
            mounts=(SandboxMount(host_relative_path="../escape", container_path="/mnt/e"),),
        ),
        SandboxExecutionPolicy(
            image=settings.approved_image,
            env_vars={"OPENAI_API_KEY": "sk-1234567890"},
        ),
    ):
        bad_req = base_req.model_copy(update={"policy": bad_policy})
        rep = validate_execution_policy(bad_req, workspace=isolated_workspace, settings=settings)
        assert rep.allowed is False

    # Reject fold leakage in training_context.
    leak_req = base_req.model_copy(
        update={
            "training_context": TrainingContextReference(
                target_column="churn",
                task_type=PipelineTaskType.BINARY_CLASSIFICATION,
                evaluation_metric="rmse",  # incompatible metric + bad fold flag
                use_validation_or_test_for_fit=True,
            )
        }
    )
    ml_bad = validate_ml_integrity(
        spec, dataset_profile=profile, task_assessment=task, request=leak_req
    )
    assert any(not c.passed for c in ml_bad)

    # Output sanitization redacts secrets, emails, paths, and truncates safely.
    raw_out = (
        "Bearer abcd12345 user@example.test C:\\Users\\Siva\\secret.csv "
        "/home/alice/key.pem " + ("X" * 200)
    )
    clean_out, truncated = sanitize_sandbox_output(raw_out, max_bytes=128)
    assert truncated is True
    assert "abcd12345" not in clean_out
    assert "user@example.test" not in clean_out
    assert "C:\\Users\\Siva" not in clean_out
    assert "/home/alice" not in clean_out
