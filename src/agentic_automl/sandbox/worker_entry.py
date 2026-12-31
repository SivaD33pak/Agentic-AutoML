"""Option A trusted in-sandbox worker entrypoint (P4/M1 boundary).

Executes inside the restricted sandbox container using structured JSON inputs only:
1. Deserializes P1 PipelineSpecification, D2 DatasetProfile, and D3 TaskUnderstandingAssessment.
2. Invokes P3 build_and_assemble_pipeline in-process to construct the unfitted sklearn Pipeline.
3. Validates the in-memory AssembledPipelineArtifact via P4 validate_pipeline_artifact.
4. Writes a structured JSON report to --output without arbitrary code or pickles.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from agentic_automl.data import DatasetProfile, TaskUnderstandingAssessment
from agentic_automl.pipelines import (
    AssemblyStatus,
    PipelineSpecification,
    build_and_assemble_pipeline,
    get_default_registry,
)
from agentic_automl.sandbox.validator import validate_pipeline_artifact


def run_worker(
    *,
    spec_path: Path,
    profile_path: Path,
    task_path: Path,
    output_path: Path,
    mode: str = "verify_p3_assembly",
    job_config_path: Path | None = None,
    dataset_path: Path | None = None,
) -> int:
    """Execute Option A in-process P3 assembly + P4 validation and optional M1 training."""
    if mode not in {"verify_p3_assembly", "m1_train"}:
        payload: dict[str, Any] = {
            "status": "failed",
            "failure_reasons": [f"Unsupported worker mode '{mode}'"],
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 2

    spec = PipelineSpecification.model_validate_json(spec_path.read_text(encoding="utf-8"))
    profile = DatasetProfile.model_validate_json(profile_path.read_text(encoding="utf-8"))
    task = TaskUnderstandingAssessment.model_validate_json(task_path.read_text(encoding="utf-8"))

    registry = get_default_registry()
    assembled = build_and_assemble_pipeline(
        spec,
        dataset_profile=profile,
        task_assessment=task,
        registry=registry,
    )
    if assembled.result.status != AssemblyStatus.SUCCEEDED or assembled.pipeline is None:
        payload = {
            "status": "failed",
            "candidate_id": spec.candidate_id,
            "assembly_status": assembled.result.status.value,
            "failure_reasons": [err.message for err in assembled.result.errors],
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 2

    report = validate_pipeline_artifact(
        assembled,
        dataset_profile=profile,
        task_assessment=task,
        registry=registry,
    )
    if mode == "verify_p3_assembly" or not report.valid:
        payload = {
            "status": "succeeded" if report.valid else "failed",
            "mode": mode,
            "candidate_id": spec.candidate_id,
            "estimator_id": assembled.result.estimator_id,
            "passthrough_used": assembled.result.passthrough_used,
            "pipeline_steps": [name for name, _ in assembled.pipeline.steps],
            "full_config_hash": assembled.result.full_config_hash,
            "preprocessing_config_hash": assembled.result.preprocessing_config_hash,
            "spec_version": assembled.result.spec_version,
            "registry_version": assembled.result.registry_version,
            "dependency_versions": assembled.result.dependency_versions,
            "artifact_validation_valid": report.valid,
            "failure_reasons": list(report.failure_reasons),
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0 if report.valid else 2

    from agentic_automl.training.worker import execute_m1_training_in_sandbox

    payload = execute_m1_training_in_sandbox(
        assembled=assembled,
        dataset_path=dataset_path,
        job_config_path=job_config_path,
        dataset_profile=profile,
        task_assessment=task,
        output_dir=output_path.parent,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0 if payload.get("status") == "succeeded" else 2


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint invoked inside the restricted Docker container."""
    parser = argparse.ArgumentParser(description="Agentic AutoML Option A sandbox worker")
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--task", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", default="verify_p3_assembly")
    parser.add_argument("--job-config", default=None, type=Path)
    parser.add_argument("--dataset", default=None, type=Path)
    args = parser.parse_args(argv)
    try:
        return run_worker(
            spec_path=args.spec,
            profile_path=args.profile,
            task_path=args.task,
            output_path=args.output,
            mode=args.mode,
            job_config_path=args.job_config,
            dataset_path=args.dataset,
        )
    except Exception as exc:
        err_payload = {
            "status": "failed",
            "failure_reasons": [f"Worker exception: {type(exc).__name__}"],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(err_payload, indent=2), encoding="utf-8")
        return 1


if __name__ == "__main__":
    sys.exit(main())
