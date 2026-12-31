"""S3.1 — Finalized fitted pipeline packager and manifest generator."""

from __future__ import annotations

import io
import platform
import uuid
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from typing import Any

import joblib
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from agentic_automl.artifacts.errors import (
    ArtifactError,
    ArtifactErrorCode,
    make_artifact_error,
)
from agentic_automl.artifacts.schemas import (
    ArtifactManifest,
    EvaluationProvenanceRef,
    FeatureColumnSpec,
    InputFeatureSchema,
    PackagingAuthorization,
    compute_manifest_provenance_signature,
    verify_packaging_authorization,
)
from agentic_automl.artifacts.settings import ArtifactSettings
from agentic_automl.contracts import (
    ArtifactReference,
    ConfigReference,
    CorrelationId,
    ErrorCategory,
    ExperimentId,
    RunId,
)
from agentic_automl.data import DatasetProfile
from agentic_automl.evaluation import SelectionOutcomeStatus, SelectionRecord
from agentic_automl.pipelines import PipelineSpecification
from agentic_automl.storage import sha256_bytes


@dataclass(frozen=True)
class PreparedArtifactPackage:
    """In-memory serialized fitted pipeline package ready for atomic S3 storage."""

    artifact_id: str
    artifact_version: str
    pipeline_bytes: bytes
    requirements_text: str
    manifest: ArtifactManifest


def _is_fitted_component(obj: Any) -> bool:
    """Return True if an estimator or transformer exhibits fitted state."""
    if obj in (None, "passthrough", "drop"):
        return False
    try:
        check_is_fitted(obj)
        return True
    except NotFittedError:
        return False
    except Exception:
        return any(
            attr.endswith("_") and not attr.startswith("__")
            for attr in getattr(obj, "__dict__", {})
        )


def collect_artifact_runtime_versions() -> dict[str, str]:
    """Collect Python and core runtime dependency versions for S3 manifest provenance."""
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in ("scikit-learn", "numpy", "pandas", "joblib", "pydantic"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = "unavailable"
    return versions


def build_requirements_text(runtime_versions: dict[str, str]) -> str:
    """Render deterministic requirements.txt content from observed runtime versions."""
    lines = [f"# python=={runtime_versions.get('python', 'unknown')}"]
    for pkg in ("scikit-learn", "numpy", "pandas", "joblib", "pydantic"):
        ver = runtime_versions.get(pkg)
        if ver and ver != "unavailable":
            lines.append(f"{pkg}=={ver}")
    return "\n".join(lines) + "\n"


def _infer_model_family(estimator_id: str) -> str:
    lowered = estimator_id.lower()
    if any(tok in lowered for tok in ("forest", "tree", "boost")):
        return "tree_ensemble"
    if any(tok in lowered for tok in ("logistic", "ridge", "lasso", "linear")):
        return "linear_model"
    if any(tok in lowered for tok in ("svc", "svr", "svm")):
        return "svm"
    if "knn" in lowered or "neighbor" in lowered:
        return "nearest_neighbors"
    if "dummy" in lowered:
        return "baseline_dummy"
    return "tabular_estimator"


class PipelinePackager:
    """S3.1 Packager verifying authorization, fitted completeness, and schema provenance."""

    def __init__(self, settings: ArtifactSettings | None = None) -> None:
        self._settings = settings if settings is not None else ArtifactSettings()

    def _verify_fitted_pipeline(
        self,
        pipeline: Any,
        *,
        spec: PipelineSpecification,
    ) -> None:
        if not isinstance(pipeline, Pipeline):
            raise ArtifactError(
                make_artifact_error(
                    ArtifactErrorCode.INCOMPLETE_PIPELINE,
                    "S3 requires a complete sklearn.pipeline.Pipeline containing preprocessing "
                    "and estimator",
                    category=ErrorCategory.VALIDATION,
                )
            )
        if len(pipeline.steps) < 2:
            raise ArtifactError(
                make_artifact_error(
                    ArtifactErrorCode.INCOMPLETE_PIPELINE,
                    "Pipeline must include both preprocessing and estimator steps",
                    category=ErrorCategory.VALIDATION,
                )
            )

        prep_name, prep_obj = pipeline.steps[0]
        est_name, est_obj = pipeline.steps[-1]
        if not isinstance(est_obj, BaseEstimator):
            raise ArtifactError(
                make_artifact_error(
                    ArtifactErrorCode.INCOMPLETE_PIPELINE,
                    f"Final pipeline step '{est_name}' must be a scikit-learn estimator",
                    category=ErrorCategory.VALIDATION,
                )
            )
        if not _is_fitted_component(est_obj):
            raise ArtifactError(
                make_artifact_error(
                    ArtifactErrorCode.UNFITTED_PIPELINE,
                    f"Final estimator step '{est_name}' is not fitted",
                    category=ErrorCategory.VALIDATION,
                )
            )
        if spec.preprocessing.enabled:
            if prep_obj in (None, "passthrough", "drop"):
                raise ArtifactError(
                    make_artifact_error(
                        ArtifactErrorCode.INCOMPLETE_PIPELINE,
                        f"Preprocessing step '{prep_name}' is missing or passthrough when "
                        "preprocessing is enabled",
                        category=ErrorCategory.VALIDATION,
                    )
                )
            if not _is_fitted_component(prep_obj):
                raise ArtifactError(
                    make_artifact_error(
                        ArtifactErrorCode.UNFITTED_PIPELINE,
                        f"Preprocessing step '{prep_name}' is not fitted",
                        category=ErrorCategory.VALIDATION,
                    )
                )

    def _build_and_verify_feature_schema(
        self,
        *,
        pipeline: Pipeline,
        spec: PipelineSpecification,
        dataset_profile: DatasetProfile | None,
    ) -> InputFeatureSchema:
        expected_num = list(spec.columns.numerical_columns)
        expected_cat = list(spec.columns.categorical_columns)
        expected_all = expected_num + expected_cat

        feature_names_in = getattr(pipeline, "feature_names_in_", None)
        if feature_names_in is None and len(pipeline.steps) > 1:
            feature_names_in = getattr(pipeline.steps[0][1], "feature_names_in_", None)

        if feature_names_in is not None:
            actual_cols = [str(col) for col in feature_names_in]
            if set(actual_cols) != set(expected_all):
                raise ArtifactError(
                    make_artifact_error(
                        ArtifactErrorCode.SCHEMA_MISMATCH,
                        "Fitted pipeline input features do not match PipelineSpecification columns",
                        category=ErrorCategory.VALIDATION,
                        details={
                            "expected_count": len(expected_all),
                            "actual_count": len(actual_cols),
                        },
                    )
                )

        col_meta_map: dict[str, tuple[str, bool]] = {}
        if dataset_profile is not None:
            profile_cols = {c.column_name: c for c in dataset_profile.columns}
            missing_in_profile = [c for c in expected_all if c not in profile_cols]
            if missing_in_profile:
                raise ArtifactError(
                    make_artifact_error(
                        ArtifactErrorCode.SCHEMA_MISMATCH,
                        "PipelineSpecification references columns absent from DatasetProfile",
                        category=ErrorCategory.VALIDATION,
                        details={"missing_count": len(missing_in_profile)},
                    )
                )
            for c_name, col_info in profile_cols.items():
                col_meta_map[c_name] = (
                    col_info.logical_type.value,
                    col_info.missing_count > 0,
                )

        specs: list[FeatureColumnSpec] = []
        for col in expected_num:
            ltype, nullable = col_meta_map.get(col, ("float", True))
            specs.append(
                FeatureColumnSpec(name=col, logical_type=ltype, nullable=nullable, role="numerical")
            )
        for col in expected_cat:
            ltype, nullable = col_meta_map.get(col, ("categorical", True))
            specs.append(
                FeatureColumnSpec(
                    name=col, logical_type=ltype, nullable=nullable, role="categorical"
                )
            )
        return InputFeatureSchema(
            columns=tuple(specs),
            target_column=spec.target_column,
            task_type=spec.task_type,
        )

    def prepare_package(
        self,
        *,
        pipeline: Any,
        spec: PipelineSpecification,
        selection_record: SelectionRecord,
        authorization: PackagingAuthorization | None,
        run_id: RunId,
        experiment_id: ExperimentId,
        correlation_id: CorrelationId,
        pipeline_config_hash: str,
        artifact_version: str = "1.0",
        artifact_id: str | None = None,
        model_family: str | None = None,
        dataset_profile: DatasetProfile | None = None,
        report_reference: ArtifactReference | None = None,
        random_seed: int | None = None,
        config_reference: ConfigReference | None = None,
        validation_score: float | None = None,
        validation_protocol: str | None = None,
        split_id: str | None = None,
    ) -> PreparedArtifactPackage:
        """Validate all S3.1 gates and build a serialized package + ArtifactManifest."""
        if not selection_record.selection_locked or selection_record.outcome_status not in {
            SelectionOutcomeStatus.SELECTED,
            SelectionOutcomeStatus.SELECTED_WITH_TIE_BREAKER,
        }:
            raise ArtifactError(
                make_artifact_error(
                    ArtifactErrorCode.UNAUTHORIZED_PACKAGING,
                    "Only an M3-locked selected candidate is eligible for S3 packaging",
                    category=ErrorCategory.VALIDATION,
                )
            )
        if selection_record.selected_candidate_id != spec.candidate_id:
            raise ArtifactError(
                make_artifact_error(
                    ArtifactErrorCode.UNAUTHORIZED_PACKAGING,
                    "Intermediate or non-selected candidate cannot be packaged as final model",
                    category=ErrorCategory.VALIDATION,
                    details={
                        "selected_candidate_id": selection_record.selected_candidate_id,
                        "provided_candidate_id": spec.candidate_id,
                    },
                )
            )
        if (
            selection_record.locked_config_hash is not None
            and selection_record.locked_config_hash != pipeline_config_hash
        ):
            raise ArtifactError(
                make_artifact_error(
                    ArtifactErrorCode.SCHEMA_MISMATCH,
                    "Pipeline config hash does not match M3 locked_config_hash",
                    category=ErrorCategory.VALIDATION,
                )
            )

        auth_ok, auth_reason = verify_packaging_authorization(
            authorization,
            run_id=run_id,
            selection_record_id=selection_record.selection_record_id,
            candidate_id=spec.candidate_id,
            experiment_id=experiment_id,
            dataset_reference=spec.dataset_reference,
            pipeline_config_hash=pipeline_config_hash,
        )
        if not auth_ok:
            raise ArtifactError(
                make_artifact_error(
                    ArtifactErrorCode.UNAUTHORIZED_PACKAGING,
                    auth_reason or "Packaging authorization failed",
                    category=ErrorCategory.VALIDATION,
                )
            )

        self._verify_fitted_pipeline(pipeline, spec=spec)
        input_schema = self._build_and_verify_feature_schema(
            pipeline=pipeline,
            spec=spec,
            dataset_profile=dataset_profile,
        )

        buf = io.BytesIO()
        joblib.dump(pipeline, buf, compress=3)
        pipeline_bytes = buf.getvalue()
        if len(pipeline_bytes) > self._settings.max_pipeline_bytes:
            raise ArtifactError(
                make_artifact_error(
                    ArtifactErrorCode.STORAGE_FAILED,
                    "Serialized pipeline exceeds configured max_pipeline_bytes limit",
                    category=ErrorCategory.RESOURCE,
                    details={"size_bytes": len(pipeline_bytes)},
                )
            )

        checksum = sha256_bytes(pipeline_bytes)
        runtime_versions = collect_artifact_runtime_versions()
        requirements_text = build_requirements_text(runtime_versions)

        eff_seed = random_seed if random_seed is not None else spec.random_state
        unavailable_fields: list[str] = []
        if eff_seed is None:
            unavailable_fields.append("random_seed")
        if config_reference is None:
            unavailable_fields.append("config_reference")
        if report_reference is None:
            unavailable_fields.append("report_reference")

        final_test_res = selection_record.final_test_result
        final_test_evaluated = bool(
            selection_record.final_test_completed
            and final_test_res is not None
            and final_test_res.test_metrics is not None
        )
        final_test_score = (
            final_test_res.test_metrics.primary_score
            if final_test_evaluated and final_test_res is not None and final_test_res.test_metrics
            else None
        )
        final_test_auth_id = (
            final_test_res.authorization_id
            if final_test_evaluated and final_test_res is not None
            else None
        )

        eff_val_score = validation_score
        eff_val_proto = validation_protocol
        eff_split_id = split_id
        if eff_val_score is None:
            for entry in selection_record.comparison_table:
                if entry.candidate_id == spec.candidate_id:
                    eff_val_score = entry.primary_score
                    break
        if final_test_res is not None and final_test_res.metric_identity is not None:
            if eff_val_proto is None:
                eff_val_proto = final_test_res.metric_identity.validation_protocol.value
            if eff_split_id is None:
                eff_split_id = final_test_res.metric_identity.split_id

        eval_unavail: list[str] = []
        if eff_val_score is None:
            eval_unavail.append("validation_score")
        if eff_val_proto is None:
            eval_unavail.append("validation_protocol")
        if eff_split_id is None:
            eval_unavail.append("split_id")
        if not final_test_evaluated:
            eval_unavail.append("final_test_score")

        eval_ref = EvaluationProvenanceRef(
            selection_record_id=selection_record.selection_record_id,
            primary_metric=selection_record.policy.primary_metric,
            direction=selection_record.policy.direction.value,
            validation_protocol=eff_val_proto,
            split_id=eff_split_id,
            validation_score=eff_val_score,
            final_test_evaluated=final_test_evaluated,
            final_test_authorization_id=final_test_auth_id,
            final_test_score=final_test_score,
            unavailable_fields=tuple(eval_unavail),
        )

        art_id = artifact_id or f"art_{uuid.uuid4().hex[:12]}"
        prep_steps = tuple(s.component_id for s in spec.preprocessing.numerical_steps) + tuple(
            s.component_id for s in spec.preprocessing.categorical_steps
        )
        prep_cfg = {
            "enabled": spec.preprocessing.enabled,
            "numerical_steps": [
                {"component_id": s.component_id, "params": dict(s.params)}
                for s in spec.preprocessing.numerical_steps
            ],
            "categorical_steps": [
                {"component_id": s.component_id, "params": dict(s.params)}
                for s in spec.preprocessing.categorical_steps
            ],
            "feature_selection": (
                {
                    "component_id": spec.preprocessing.feature_selection.component_id,
                    "params": dict(spec.preprocessing.feature_selection.params),
                }
                if spec.preprocessing.feature_selection is not None
                else None
            ),
        }

        prov_sig = compute_manifest_provenance_signature(
            artifact_id=art_id,
            artifact_version=artifact_version,
            run_id=run_id,
            experiment_id=experiment_id,
            candidate_id=spec.candidate_id,
            selection_record_id=selection_record.selection_record_id,
            pipeline_config_hash=pipeline_config_hash,
            pipeline_checksum_sha256=checksum.digest,
            pipeline_size_bytes=len(pipeline_bytes),
            trusted_producer="agentic_automl.s3",
        )

        manifest = ArtifactManifest(
            artifact_id=art_id,
            artifact_version=artifact_version,
            run_id=run_id,
            experiment_id=experiment_id,
            candidate_id=spec.candidate_id,
            selection_record_id=selection_record.selection_record_id,
            correlation_id=correlation_id,
            dataset_reference=spec.dataset_reference,
            task_type=spec.task_type,
            target_column=spec.target_column,
            model_family=model_family or _infer_model_family(spec.estimator.component_id),
            estimator_id=spec.estimator.component_id,
            hyperparameters=dict(spec.estimator.params),
            preprocessing_steps=prep_steps,
            preprocessing_config=prep_cfg,
            pipeline_spec_version=spec.spec_version,
            registry_version=spec.registry_version,
            pipeline_config_hash=pipeline_config_hash,
            input_feature_schema=input_schema,
            evaluation_reference=eval_ref,
            report_reference=report_reference,
            runtime_versions=runtime_versions,
            random_seed=eff_seed,
            config_reference=config_reference,
            pipeline_checksum=checksum,
            pipeline_size_bytes=len(pipeline_bytes),
            provenance_signature_sha256=prov_sig,
            unavailable_provenance_fields=tuple(unavailable_fields),
        )
        return PreparedArtifactPackage(
            artifact_id=art_id,
            artifact_version=artifact_version,
            pipeline_bytes=pipeline_bytes,
            requirements_text=requirements_text,
            manifest=manifest,
        )
