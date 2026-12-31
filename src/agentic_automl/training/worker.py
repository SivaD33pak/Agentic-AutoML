"""Option A M1 in-sandbox worker executed directly inside the P4 container process."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from agentic_automl.contracts import ErrorCategory
from agentic_automl.data import DatasetProfile, TaskUnderstandingAssessment
from agentic_automl.pipelines import AssembledPipelineArtifact
from agentic_automl.training.executor import TrainingExecutor, build_failure_training_result
from agentic_automl.training.schemas import (
    EvaluationScope,
    FinalTestEvaluationResult,
    TrainingError,
    TrainingErrorCode,
    TrainingJobRequest,
    TrainingJobStatus,
    make_training_error,
)

_ERROR_TO_STATUS = {
    TrainingErrorCode.INVALID_CONFIG.value: TrainingJobStatus.INVALID_CONFIG,
    TrainingErrorCode.INCOMPATIBLE_INPUT.value: TrainingJobStatus.INCOMPATIBLE_INPUT,
    TrainingErrorCode.SPLIT_FAILED.value: TrainingJobStatus.INCOMPATIBLE_INPUT,
    TrainingErrorCode.FIT_FAILED.value: TrainingJobStatus.FIT_FAILED,
    TrainingErrorCode.METRIC_FAILED.value: TrainingJobStatus.METRIC_FAILED,
    TrainingErrorCode.INVALID_PREDICTIONS.value: TrainingJobStatus.METRIC_FAILED,
    TrainingErrorCode.FINAL_TEST_UNAUTHORIZED.value: TrainingJobStatus.FINAL_TEST_UNAUTHORIZED,
}


def execute_m1_training_in_sandbox(
    *,
    assembled: AssembledPipelineArtifact,
    dataset_path: Path | None,
    job_config_path: Path | None,
    dataset_profile: DatasetProfile,
    task_assessment: TaskUnderstandingAssessment,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute M1 training/evaluation using the exact in-memory P3/P4 pipeline object."""
    started = time.monotonic()
    if assembled.pipeline is None or assembled.result.full_config_hash is None:
        return {
            "status": "failed",
            "mode": "m1_train",
            "failure_reasons": ["Assembled pipeline artifact is missing inside sandbox worker"],
        }
    if job_config_path is None or not job_config_path.is_file():
        return {
            "status": "failed",
            "mode": "m1_train",
            "failure_reasons": ["Missing --job-config input for m1_train worker mode"],
        }
    if dataset_path is None or not dataset_path.is_file():
        return {
            "status": "failed",
            "mode": "m1_train",
            "failure_reasons": ["Missing --dataset CSV input for m1_train worker mode"],
        }

    pipeline_obj_id = id(assembled.pipeline)
    job = TrainingJobRequest.model_validate_json(job_config_path.read_text(encoding="utf-8"))
    header_arg = 0 if job.dataset_has_header else None
    df = pd.read_csv(
        dataset_path,
        sep=job.dataset_delimiter,
        encoding=job.dataset_encoding,
        header=header_arg,
    )
    for col in df.columns:
        if col != job.target_column and pd.api.types.is_bool_dtype(df[col]):
            df[col] = (
                df[col]
                .astype("object")
                .where(df[col].notna(), None)
                .map(lambda v: None if v is None else str(v).lower())
            )

    executor = TrainingExecutor()
    if job.evaluation_scope == EvaluationScope.FINAL_TEST:
        try:
            final_res, fitted_pipe = executor.execute_final_test_with_pipeline(
                job,
                assembled=assembled,
                df=df,
                task_assessment=task_assessment,
            )
            if job.persist_finalized_pipeline and output_dir is not None:
                output_dir.mkdir(parents=True, exist_ok=True)
                pipe_path = output_dir / "finalized_pipeline.joblib"
                joblib.dump(fitted_pipe, pipe_path, compress=3)
                digest = hashlib.sha256(pipe_path.read_bytes()).hexdigest()
                final_res = final_res.model_copy(
                    update={
                        "finalized_pipeline_relpath": "finalized_pipeline.joblib",
                        "finalized_pipeline_sha256": digest,
                    }
                )
            return {
                "status": "succeeded",
                "mode": "m1_train",
                "evaluation_scope": EvaluationScope.FINAL_TEST.value,
                "candidate_id": job.candidate_id,
                "full_config_hash": assembled.result.full_config_hash,
                "same_pipeline_object_verified": id(assembled.pipeline) == pipeline_obj_id,
                "final_test_result": final_res.model_dump(mode="json"),
                "failure_reasons": [],
            }
        except TrainingError as exc:
            status = _ERROR_TO_STATUS.get(exc.error_info.code, TrainingJobStatus.FIT_FAILED)
            assert job.final_test_authorization is not None
            failed_final = FinalTestEvaluationResult(
                run_id=job.run_id,
                experiment_id=job.experiment_id,
                candidate_id=job.candidate_id,
                selection_record_id=job.final_test_authorization.selection_record_id,
                authorization_id=job.final_test_authorization.authorization_id,
                dataset_reference=job.dataset_reference,
                pipeline_config_hash=assembled.result.full_config_hash,
                status=status,
                duration_seconds=max(0.0, time.monotonic() - started),
                same_pipeline_object_verified=True,
                error=exc.error_info,
            )
            return {
                "status": "failed",
                "mode": "m1_train",
                "evaluation_scope": EvaluationScope.FINAL_TEST.value,
                "candidate_id": job.candidate_id,
                "full_config_hash": assembled.result.full_config_hash,
                "same_pipeline_object_verified": True,
                "final_test_result": failed_final.model_dump(mode="json"),
                "failure_reasons": [exc.error_info.message],
            }

    try:
        train_res, _ = executor.execute_development(
            job,
            assembled=assembled,
            df=df,
            dataset_profile=dataset_profile,
            task_assessment=task_assessment,
        )
        return {
            "status": "succeeded",
            "mode": "m1_train",
            "evaluation_scope": EvaluationScope.DEVELOPMENT_VALIDATION.value,
            "candidate_id": job.candidate_id,
            "full_config_hash": assembled.result.full_config_hash,
            "same_pipeline_object_verified": (
                train_res.same_pipeline_object_verified
                and id(assembled.pipeline) == pipeline_obj_id
            ),
            "training_result": train_res.model_dump(mode="json"),
            "failure_reasons": [],
        }
    except TrainingError as exc:
        status = _ERROR_TO_STATUS.get(exc.error_info.code, TrainingJobStatus.FIT_FAILED)
        failed_res = build_failure_training_result(
            job,
            assembled=assembled,
            status=status,
            error_info=exc.error_info,
            duration_seconds=max(0.0, time.monotonic() - started),
        )
        return {
            "status": "failed",
            "mode": "m1_train",
            "evaluation_scope": EvaluationScope.DEVELOPMENT_VALIDATION.value,
            "candidate_id": job.candidate_id,
            "full_config_hash": assembled.result.full_config_hash,
            "same_pipeline_object_verified": True,
            "training_result": failed_res.model_dump(mode="json"),
            "failure_reasons": [exc.error_info.message],
        }
    except Exception as exc:
        err = make_training_error(
            TrainingErrorCode.FIT_FAILED,
            f"Unexpected worker failure: {type(exc).__name__}",
            category=ErrorCategory.EXECUTION,
        )
        failed_res = build_failure_training_result(
            job,
            assembled=assembled,
            status=TrainingJobStatus.FIT_FAILED,
            error_info=err,
            duration_seconds=max(0.0, time.monotonic() - started),
        )
        return {
            "status": "failed",
            "mode": "m1_train",
            "evaluation_scope": EvaluationScope.DEVELOPMENT_VALIDATION.value,
            "candidate_id": job.candidate_id,
            "full_config_hash": assembled.result.full_config_hash,
            "same_pipeline_object_verified": True,
            "training_result": failed_res.model_dump(mode="json"),
            "failure_reasons": [err.message],
        }
