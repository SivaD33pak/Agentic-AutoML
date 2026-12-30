"""D4 Privacy Detection & Context Sanitization for Agentic AutoML (XIV-23, XIV-39–XIV-43).

Owns deterministic sensitive-information detection, three-level privacy classification
with auditable user overrides, metadata-first adaptive context sanitization, local-only
MVP destination enforcement, protected local alias mappings, fail-closed pre-release
validation, privacy-safe audit logging, and the D4->F2 privacy gate integration.
"""

from agentic_automl.privacy.classification import (
    PrivacyOverrideStore,
    classify_and_apply_overrides,
)
from agentic_automl.privacy.detection import detect_sensitive_fields
from agentic_automl.privacy.mappings import ProtectedMappingStore
from agentic_automl.privacy.policy import (
    D4F2InferenceGate,
    D4SanitizedObjectiveClarifier,
    PrivacyAuditStore,
    PrivacyController,
    evaluate_destination_policy,
    validate_candidate_context,
)
from agentic_automl.privacy.sanitization import build_sanitized_context
from agentic_automl.privacy.schemas import (
    ColumnPrivacyClassification,
    ContextLevel,
    DestinationKind,
    DestinationPolicyDecision,
    DetectionMethod,
    DetectionReport,
    OverrideAction,
    PrivacyAssessment,
    PrivacyAuditRecord,
    PrivacyClassification,
    PrivacyError,
    PrivacyErrorCode,
    PrivacyValidationResult,
    ProtectedAliasMapping,
    ProtectedMappingReference,
    SanitizationMethod,
    SanitizedColumnContext,
    SanitizedContextPayload,
    SensitiveCategory,
    SensitiveFinding,
    UserOverrideRecord,
    UserOverrideRequest,
    ValidationOutcome,
    make_privacy_error,
)
from agentic_automl.privacy.settings import PrivacySettings

__all__ = [
    "ColumnPrivacyClassification",
    "ContextLevel",
    "D4F2InferenceGate",
    "D4SanitizedObjectiveClarifier",
    "DestinationKind",
    "DestinationPolicyDecision",
    "DetectionMethod",
    "DetectionReport",
    "OverrideAction",
    "PrivacyAssessment",
    "PrivacyAuditRecord",
    "PrivacyAuditStore",
    "PrivacyClassification",
    "PrivacyController",
    "PrivacyError",
    "PrivacyErrorCode",
    "PrivacyOverrideStore",
    "PrivacySettings",
    "PrivacyValidationResult",
    "ProtectedAliasMapping",
    "ProtectedMappingReference",
    "ProtectedMappingStore",
    "SanitizationMethod",
    "SanitizedColumnContext",
    "SanitizedContextPayload",
    "SensitiveCategory",
    "SensitiveFinding",
    "UserOverrideRecord",
    "UserOverrideRequest",
    "ValidationOutcome",
    "build_sanitized_context",
    "classify_and_apply_overrides",
    "detect_sensitive_fields",
    "evaluate_destination_policy",
    "make_privacy_error",
    "validate_candidate_context",
]
