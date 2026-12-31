"""Section 08 S3 Model & Pipeline Artifact Management.

- S3.1 (XIV-140): Authorized finalized fitted-pipeline packaging & ArtifactManifest.
- S3.2 (XIV-141): Shared local artifact store, identity & explicit version safety.
- S3.3 (XIV-142): Integrity verification, trusted loading & prediction smoke test.
- S3.4 (XIV-143): Authoritative artifact retrieval & complete-package export.
"""

from agentic_automl.artifacts.errors import (
    ArtifactError,
    ArtifactErrorCode,
    make_artifact_error,
)
from agentic_automl.artifacts.manager import ArtifactManager
from agentic_automl.artifacts.packager import (
    PipelinePackager,
    PreparedArtifactPackage,
    build_requirements_text,
    collect_artifact_runtime_versions,
)
from agentic_automl.artifacts.schemas import (
    ArtifactLifecycleState,
    ArtifactManifest,
    ArtifactSummary,
    ArtifactVerificationReport,
    EvaluationProvenanceRef,
    ExportedPackageBundle,
    FeatureColumnSpec,
    InputFeatureSchema,
    PackagingAuthorization,
    VerificationCheckResult,
    VerificationCheckStatus,
    assert_artifact_safe_mapping,
    assert_artifact_safe_text,
    compute_manifest_provenance_signature,
    compute_packaging_auth_signature,
    issue_packaging_authorization,
    verify_packaging_authorization,
)
from agentic_automl.artifacts.settings import ArtifactSettings
from agentic_automl.artifacts.store import (
    SharedArtifactStore,
    StoredArtifactIndexEntry,
    TrustedUnitPaths,
)
from agentic_automl.artifacts.verifier import (
    ArtifactVerifier,
    build_synthetic_smoke_input,
    reject_untrusted_artifact_path,
)

__all__ = [
    "ArtifactError",
    "ArtifactErrorCode",
    "ArtifactLifecycleState",
    "ArtifactManager",
    "ArtifactManifest",
    "ArtifactSettings",
    "ArtifactSummary",
    "ArtifactVerificationReport",
    "ArtifactVerifier",
    "EvaluationProvenanceRef",
    "ExportedPackageBundle",
    "FeatureColumnSpec",
    "InputFeatureSchema",
    "PackagingAuthorization",
    "PipelinePackager",
    "PreparedArtifactPackage",
    "SharedArtifactStore",
    "StoredArtifactIndexEntry",
    "TrustedUnitPaths",
    "VerificationCheckResult",
    "VerificationCheckStatus",
    "assert_artifact_safe_mapping",
    "assert_artifact_safe_text",
    "build_requirements_text",
    "build_synthetic_smoke_input",
    "collect_artifact_runtime_versions",
    "compute_manifest_provenance_signature",
    "compute_packaging_auth_signature",
    "issue_packaging_authorization",
    "make_artifact_error",
    "reject_untrusted_artifact_path",
    "verify_packaging_authorization",
]
