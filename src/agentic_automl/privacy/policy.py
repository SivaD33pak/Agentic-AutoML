"""D4.4 Local-Only Policy, D4.5 Fail-Closed Validation, Audit Store & F2/D3 Gates."""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import urlparse

from agentic_automl.config import ManagedWorkspace
from agentic_automl.contracts import (
    ErrorCategory,
    PrivacyDecisionReference,
)
from agentic_automl.data import (
    AccuracyLabel,
    DatasetManager,
    DatasetProfile,
    DeletionAckResult,
    ObjectiveClarificationResult,
    ProfilingStatus,
)
from agentic_automl.llm import (
    InferenceRequest,
    InferenceResponse,
    LLMMessage,
    LLMProvider,
    MessageRole,
    ResponseFormatMode,
    StructuredOutputSpec,
)
from agentic_automl.privacy.classification import (
    PrivacyOverrideStore,
    classify_and_apply_overrides,
)
from agentic_automl.privacy.detection import detect_sensitive_fields
from agentic_automl.privacy.mappings import ProtectedMappingStore
from agentic_automl.privacy.sanitization import build_sanitized_context
from agentic_automl.privacy.schemas import (
    ColumnPrivacyClassification,
    DestinationKind,
    DestinationPolicyDecision,
    PrivacyAssessment,
    PrivacyAuditRecord,
    PrivacyClassification,
    PrivacyError,
    PrivacyErrorCode,
    PrivacyValidationResult,
    ProtectedMappingReference,
    SanitizationMethod,
    SanitizedContextPayload,
    UserOverrideRequest,
    ValidationOutcome,
    make_privacy_error,
)
from agentic_automl.privacy.settings import PrivacySettings
from agentic_automl.storage import atomic_write_text

_AUDIT_LOGGER = logging.getLogger("agentic_automl.privacy.audit")

_LEAK_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_LEAK_SSN_RE = re.compile(r"(?<![.\d-])\d{3}-\d{2}-\d{4}(?![.\d-])")
_LEAK_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b")
_LEAK_CARD_RE = re.compile(r"(?<![.\d])(?:\d{4}[-\s]?){3}\d{4}(?![.\d])")


def evaluate_destination_policy(
    destination_kind: DestinationKind,
    endpoint: str,
    settings: PrivacySettings | None = None,
) -> DestinationPolicyDecision:
    """Enforce D4.4 MVP local-only LLM policy (no external destinations or fallback)."""
    cfg = settings if settings is not None else PrivacySettings()
    cleaned_endpoint = endpoint.strip()
    if destination_kind != DestinationKind.LOCAL_LLM:
        return DestinationPolicyDecision(
            destination_kind=destination_kind,
            endpoint=cleaned_endpoint or "<unspecified>",
            allowed=False,
            policy_version=cfg.policy_version,
            reason=(
                "External LLM destinations are out of MVP scope and blocked by D4 policy "
                "(no hidden fallback permitted)"
            ),
            external_fallback_permitted=False,
        )

    parsed = urlparse(cleaned_endpoint)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or host not in cfg.permitted_local_hosts:
        return DestinationPolicyDecision(
            destination_kind=destination_kind,
            endpoint=cleaned_endpoint or "<invalid>",
            allowed=False,
            policy_version=cfg.policy_version,
            reason=(
                "Configured LLM endpoint is not an approved loopback local runtime host"
            ),
            external_fallback_permitted=False,
        )

    return DestinationPolicyDecision(
        destination_kind=DestinationKind.LOCAL_LLM,
        endpoint=cleaned_endpoint,
        allowed=True,
        policy_version=cfg.policy_version,
        reason="Approved local loopback LLM runtime destination under MVP policy",
        external_fallback_permitted=False,
    )


def validate_candidate_context(
    *,
    profile: DatasetProfile,
    classifications: tuple[ColumnPrivacyClassification, ...],
    sanitized_context: SanitizedContextPayload | None,
    mapping_reference: ProtectedMappingReference | None,
    mapping_store: ProtectedMappingStore,
    destination_decision: DestinationPolicyDecision,
    raw_tokens_by_col: Mapping[str, tuple[str, ...]],
    candidate_text: str | None = None,
) -> PrivacyValidationResult:
    """D4.5 fail-closed pre-release privacy validation across all 7 mandatory controls."""
    checks_passed: list[str] = []
    failures: list[str] = []
    warnings: list[str] = []

    # 1. Destination authorized.
    if (
        not destination_decision.allowed
        or destination_decision.destination_kind != DestinationKind.LOCAL_LLM
    ):
        failures.append(f"Unauthorized LLM destination: {destination_decision.reason}")
    else:
        checks_passed.append("destination_authorized")

    # 2. D2 profile evidence sufficiency (incomplete/unavailable check per D2 Section 15).
    if profile.status == ProfilingStatus.FAILED or profile.schema_accuracy.label in {
        AccuracyLabel.UNAVAILABLE,
        AccuracyLabel.INCOMPLETE,
    }:
        failures.append(
            "D2 profile schema evidence is incomplete or unavailable for safe privacy release"
        )
    else:
        checks_passed.append("d2_evidence_sufficient")
        if profile.distributions_accuracy.label != AccuracyLabel.EXACT:
            warnings.append(
                f"D2 distributions accuracy is '{profile.distributions_accuracy.label.value}'"
            )

    # 3. Completed sanitization & exact dataset/version alignment.
    if sanitized_context is None:
        failures.append("Sanitized context payload was not produced")
        return PrivacyValidationResult(
            outcome=ValidationOutcome.BLOCKED,
            passed=False,
            checks_passed=tuple(checks_passed),
            failure_reasons=tuple(failures),
            warnings=tuple(warnings),
        )

    if (
        sanitized_context.dataset_reference.dataset_id != profile.dataset_reference.dataset_id
        or sanitized_context.dataset_reference.dataset_version
        != profile.dataset_reference.dataset_version
    ):
        failures.append("Sanitized context dataset/version does not match profiled dataset version")
    else:
        checks_passed.append("sanitization_version_aligned")

    # 4. Protected alias mapping must exist and be readable locally for exact version.
    loaded_mapping = None
    if mapping_reference is None:
        failures.append("Protected alias mapping reference is missing")
    else:
        try:
            loaded_mapping = mapping_store.get_mapping(
                profile.dataset_reference.dataset_id,
                profile.dataset_reference.dataset_version,
            )
            checks_passed.append("protected_mapping_verified")
        except PrivacyError as exc:
            failures.append(exc.error_info.message)

    # Serialize payload and candidate text for deterministic leakage inspection.
    serialized = sanitized_context.model_dump_json()
    combined_text = serialized if candidate_text is None else f"{serialized}\n{candidate_text}"

    # 5. Alias mapping exclusion check.
    if loaded_mapping is not None and (
        loaded_mapping.mapping_id in combined_text
        or "alias_to_original" in combined_text
        or "original_to_alias" in combined_text
    ):
        failures.append(
            "Protected alias mapping content or mapping_id leaked into candidate context"
        )
    else:
        checks_passed.append("alias_mapping_excluded")

    # 6. Original sensitive/aliased column name exclusion check.
    exposed_names: list[str] = []
    for cls in classifications:
        if (
            cls.effective_classification != PrivacyClassification.NO_INDICATOR_DETECTED
            or cls.mandatory_value_protection_active
        ) and re.search(
            rf"(?<![A-Za-z0-9_]){re.escape(cls.column_name)}(?![A-Za-z0-9_])",
            combined_text,
            flags=re.IGNORECASE,
        ):
            exposed_names.append(cls.column_name)

    if exposed_names:
        failures.append(
            f"Original sensitive column name(s) exposed in candidate context ({len(exposed_names)})"
        )
    else:
        checks_passed.append("sensitive_column_names_excluded")

    # 7. Raw sensitive values & recognizable PII pattern exclusion check.
    raw_value_hit = False
    for col_tokens in raw_tokens_by_col.values():
        for tok in col_tokens:
            if len(tok) >= 4 and tok in combined_text:
                raw_value_hit = True
                break
        if raw_value_hit:
            break

    if not raw_value_hit and (
        _LEAK_EMAIL_RE.search(combined_text)
        or _LEAK_SSN_RE.search(combined_text)
        or _LEAK_IBAN_RE.search(combined_text)
        or _LEAK_CARD_RE.search(combined_text)
    ):
        raw_value_hit = True

    if raw_value_hit:
        failures.append("Raw sensitive or recognizable PII value detected in candidate context")
    else:
        checks_passed.append("raw_sensitive_values_excluded")

    passed = len(failures) == 0
    return PrivacyValidationResult(
        outcome=ValidationOutcome.APPROVED if passed else ValidationOutcome.BLOCKED,
        passed=passed,
        checks_passed=tuple(checks_passed),
        failure_reasons=tuple(failures),
        warnings=tuple(warnings),
    )


class PrivacyAuditStore:
    """Persisted privacy-safe D4 audit log store (zero raw values or mappings)."""

    def __init__(self, workspace: ManagedWorkspace) -> None:
        self._workspace = workspace

    def record(self, audit: PrivacyAuditRecord) -> str:
        rel = (
            f"privacy/audit/{audit.dataset_reference.dataset_id}/"
            f"{audit.dataset_reference.dataset_version}/{audit.audit_id}.json"
        )
        outcome = atomic_write_text(
            self._workspace,
            rel,
            audit.model_dump_json(indent=2),
            restricted_permissions=True,
        )
        if not outcome.ok or outcome.logical_target is None:
            raise PrivacyError(
                make_privacy_error(
                    PrivacyErrorCode.PERSISTENCE_FAILED,
                    "Failed to persist D4 privacy audit record",
                    category=ErrorCategory.PERSISTENCE,
                    cause=outcome.error,
                )
            )
        _AUDIT_LOGGER.info(
            "d4_privacy_audit audit_id=%s dataset_id=%s version_id=%s destination=%s outcome=%s",
            audit.audit_id,
            audit.dataset_reference.dataset_id,
            audit.dataset_reference.dataset_version,
            audit.destination_kind.value,
            audit.validation_outcome.value,
        )
        return outcome.logical_target


class PrivacyController:
    """Orchestrator for D4.1–D4.5 privacy assessment, sanitization, policy, and deletion."""

    def __init__(
        self,
        workspace: ManagedWorkspace,
        dataset_manager: DatasetManager,
        settings: PrivacySettings | None = None,
    ) -> None:
        self._workspace = workspace
        self._dataset_manager = dataset_manager
        self._settings = settings if settings is not None else PrivacySettings()
        self._override_store = PrivacyOverrideStore(workspace)
        self._mapping_store = ProtectedMappingStore(workspace)
        self._audit_store = PrivacyAuditStore(workspace)

    @property
    def settings(self) -> PrivacySettings:
        return self._settings

    @property
    def mapping_store(self) -> ProtectedMappingStore:
        return self._mapping_store

    @property
    def override_store(self) -> PrivacyOverrideStore:
        return self._override_store

    def delete_mappings(
        self, dataset_id: str, version_ids: tuple[str, ...]
    ) -> DeletionAckResult:
        """D1 MappingDeletionHandler implementation delegating to ProtectedMappingStore."""
        return self._mapping_store.delete_mappings(dataset_id, version_ids)

    def assess_and_sanitize(
        self,
        *,
        dataset_id: str,
        version_id: str,
        profile: DatasetProfile,
        destination_kind: DestinationKind = DestinationKind.LOCAL_LLM,
        endpoint: str = "http://127.0.0.1:11434",
        user_declared_columns: Sequence[str] = (),
        overrides: Sequence[UserOverrideRequest] = (),
        include_samples: bool = False,
        sample_justification: str | None = None,
        column_method_overrides: Mapping[str, SanitizationMethod] | None = None,
        run_id: str | None = None,
    ) -> PrivacyAssessment:
        """Execute full D4.1->D4.5 assessment, sanitization, validation, and audit recording."""
        version_record = self._dataset_manager.get_version(dataset_id, version_id)
        detection_report, raw_tokens = detect_sensitive_fields(
            self._dataset_manager,
            dataset_id=dataset_id,
            version_id=version_id,
            profile=profile,
            settings=self._settings,
            user_declared_columns=user_declared_columns,
        )

        existing_overrides = self._override_store.load_overrides(dataset_id, version_id)
        classifications = classify_and_apply_overrides(
            profile,
            detection_report,
            target_column=profile.confirmed_target_column,
            overrides=overrides,
            existing_overrides=existing_overrides,
        )
        updated_overrides = [c.override for c in classifications if c.override is not None]
        if overrides or updated_overrides:
            self._override_store.save_overrides(dataset_id, version_id, updated_overrides)

        dest_decision = evaluate_destination_policy(
            destination_kind, endpoint, settings=self._settings
        )

        sanitized_payload: SanitizedContextPayload | None = None
        mapping_ref: ProtectedMappingReference | None = None
        sanitization_err: str | None = None
        if dest_decision.allowed:
            try:
                sanitized_payload, mapping_ref = build_sanitized_context(
                    self._dataset_manager,
                    version_record=version_record,
                    profile=profile,
                    classifications=classifications,
                    mapping_store=self._mapping_store,
                    settings=self._settings,
                    include_samples=include_samples,
                    sample_justification=sample_justification,
                    column_method_overrides=column_method_overrides,
                )
            except PrivacyError as exc:
                sanitization_err = exc.error_info.message

        validation = validate_candidate_context(
            profile=profile,
            classifications=classifications,
            sanitized_context=sanitized_payload,
            mapping_reference=mapping_ref,
            mapping_store=self._mapping_store,
            destination_decision=dest_decision,
            raw_tokens_by_col=raw_tokens,
        )
        if sanitization_err is not None and sanitization_err not in validation.failure_reasons:
            validation = validation.model_copy(
                update={
                    "outcome": ValidationOutcome.BLOCKED,
                    "passed": False,
                    "failure_reasons": (sanitization_err, *validation.failure_reasons),
                }
            )

        authorized = dest_decision.allowed and validation.passed
        sanitized_context_ref: str | None = None
        if authorized and sanitized_payload is not None:
            ctx_rel = f"privacy/sanitized/{dataset_id}/{version_id}.json"
            ctx_out = atomic_write_text(
                self._workspace,
                ctx_rel,
                sanitized_payload.model_dump_json(indent=2),
                restricted_permissions=True,
            )
            if not ctx_out.ok or ctx_out.logical_target is None:
                authorized = False
                validation = validation.model_copy(
                    update={
                        "outcome": ValidationOutcome.BLOCKED,
                        "passed": False,
                        "failure_reasons": (
                            "Failed to persist sanitized context artifact",
                            *validation.failure_reasons,
                        ),
                    }
                )
            else:
                sanitized_context_ref = ctx_out.logical_target

        categories = tuple(
            sorted({f.category for f in detection_report.findings}, key=lambda x: x.value)
        )
        methods = tuple(
            sorted({f.method for f in detection_report.findings}, key=lambda x: x.value)
        )
        san_methods = (
            tuple(
                sorted(
                    {m for c in sanitized_payload.columns for m in c.sanitization_methods},
                    key=lambda x: x.value,
                )
            )
            if sanitized_payload is not None
            else ()
        )

        audit = PrivacyAuditRecord(
            audit_id=f"aud_{uuid.uuid4().hex[:12]}",
            dataset_reference=profile.dataset_reference,
            policy_version=self._settings.policy_version,
            detection_categories=categories,
            detection_methods=methods,
            override_count=len(updated_overrides),
            sanitization_methods=san_methods,
            destination_kind=destination_kind,
            destination_allowed=dest_decision.allowed,
            validation_outcome=validation.outcome,
            failure_reasons=validation.failure_reasons,
            warnings=validation.warnings,
        )
        self._audit_store.record(audit)

        return PrivacyAssessment(
            decision_id=f"priv_{uuid.uuid4().hex[:12]}",
            run_id=run_id,
            dataset_reference=profile.dataset_reference,
            policy_version=self._settings.policy_version,
            local_ml_authorized=True,
            llm_context_release_authorized=authorized,
            detection_report=detection_report,
            classifications=classifications,
            destination_decision=dest_decision,
            validation=validation,
            mapping_reference=mapping_ref if authorized else None,
            sanitized_context=sanitized_payload if authorized else None,
            sanitized_context_ref=sanitized_context_ref,
            audit_record=audit,
        )

    def revalidate_candidate_payload(
        self,
        *,
        profile: DatasetProfile,
        assessment: PrivacyAssessment,
        destination_kind: DestinationKind,
        endpoint: str,
        candidate_text: str,
    ) -> PrivacyValidationResult:
        """Re-validate a candidate LLM prompt payload before F2 dispatch (D4.5)."""
        _, raw_tokens = detect_sensitive_fields(
            self._dataset_manager,
            dataset_id=profile.dataset_reference.dataset_id,
            version_id=profile.dataset_reference.dataset_version,
            profile=profile,
            settings=self._settings,
        )
        dest_decision = evaluate_destination_policy(
            destination_kind, endpoint, settings=self._settings
        )
        return validate_candidate_context(
            profile=profile,
            classifications=assessment.classifications,
            sanitized_context=assessment.sanitized_context,
            mapping_reference=assessment.mapping_reference,
            mapping_store=self._mapping_store,
            destination_decision=dest_decision,
            raw_tokens_by_col=raw_tokens,
            candidate_text=candidate_text,
        )


class D4F2InferenceGate:
    """Authorized bridge dispatching D4-validated dataset context to F2 local Ollama."""

    def __init__(
        self,
        provider: LLMProvider,
        privacy_controller: PrivacyController,
    ) -> None:
        self._provider = provider
        self._privacy = privacy_controller

    def infer_with_sanitized_context(
        self,
        *,
        request_id: str,
        run_id: str,
        correlation_id: str,
        requester: str,
        profile: DatasetProfile,
        assessment: PrivacyAssessment,
        system_prompt: str,
        user_instruction: str,
        response_format: StructuredOutputSpec,
        task_id: str | None = None,
    ) -> InferenceResponse:
        """Validate D4 release and local destination, then execute F2 inference (no fallback)."""
        if not assessment.llm_context_release_authorized or assessment.sanitized_context is None:
            raise PrivacyError(
                make_privacy_error(
                    PrivacyErrorCode.VALIDATION_FAILED,
                    "D4 privacy assessment did not authorize LLM context release",
                    category=ErrorCategory.PRIVACY,
                    details={"failure_reasons": list(assessment.validation.failure_reasons)},
                )
            )

        sanitized_json = assessment.sanitized_context.model_dump_json()
        user_content = f"{user_instruction}\n\nSanitized Dataset Context:\n{sanitized_json}"
        combined_text = f"{system_prompt}\n{user_content}"

        recheck = self._privacy.revalidate_candidate_payload(
            profile=profile,
            assessment=assessment,
            destination_kind=DestinationKind.LOCAL_LLM,
            endpoint=self._provider.settings.endpoint,
            candidate_text=combined_text,
        )
        if not recheck.passed:
            raise PrivacyError(
                make_privacy_error(
                    PrivacyErrorCode.VALIDATION_FAILED,
                    "Candidate LLM payload failed final D4.5 validation before F2 dispatch",
                    category=ErrorCategory.PRIVACY,
                    details={"failure_reasons": list(recheck.failure_reasons)},
                )
            )

        llm_req = InferenceRequest(
            request_id=request_id,
            run_id=run_id,
            correlation_id=correlation_id,
            task_id=task_id,
            requester=requester,
            messages=(
                LLMMessage(role=MessageRole.SYSTEM, content=system_prompt),
                LLMMessage(role=MessageRole.USER, content=user_content),
            ),
            response_format=response_format,
            contains_dataset_context=True,
            privacy_decision=assessment.to_f3_decision_reference(),
        )
        # Local F2 inference only — failures are returned directly with zero external fallback.
        return self._provider.infer(llm_req)


class D4SanitizedObjectiveClarifier:
    """D3 SanitizedObjectiveClarifier implementation routed through D4 + F2."""

    def __init__(
        self,
        *,
        gate: D4F2InferenceGate,
        profile: DatasetProfile,
        assessment: PrivacyAssessment,
        run_id: str,
        correlation_id: str,
        request_id: str,
    ) -> None:
        self._gate = gate
        self._profile = profile
        self._assessment = assessment
        self._run_id = run_id
        self._correlation_id = correlation_id
        self._request_id = request_id

    def clarify_objective(
        self,
        *,
        objective_text: str,
        sanitized_context: Mapping[str, Any],
        privacy_decision: PrivacyDecisionReference,
    ) -> ObjectiveClarificationResult:
        """Invoke F2 with D4-validated context to clarify ambiguous natural-language objectives."""
        if privacy_decision.decision_id != self._assessment.decision_id:
            raise PrivacyError(
                make_privacy_error(
                    PrivacyErrorCode.VALIDATION_FAILED,
                    "PrivacyDecisionReference does not match active D4 PrivacyAssessment",
                    category=ErrorCategory.PRIVACY,
                )
            )
        schema = {
            "type": "object",
            "required": ["suggested_task_hint", "clarification_note", "still_ambiguous"],
            "properties": {
                "suggested_task_hint": {
                    "type": "string",
                    "enum": ["classification", "regression", "unspecified"],
                },
                "clarification_note": {"type": "string"},
                "still_ambiguous": {"type": "boolean"},
            },
            "additionalProperties": False,
        }
        resp = self._gate.infer_with_sanitized_context(
            request_id=self._request_id,
            run_id=self._run_id,
            correlation_id=self._correlation_id,
            requester="D3.task_clarifier",
            profile=self._profile,
            assessment=self._assessment,
            system_prompt=(
                "You assist with clarifying whether a supervised tabular ML objective describes "
                "classification or regression using sanitized metadata only."
            ),
            user_instruction=f"Objective: {objective_text}",
            response_format=StructuredOutputSpec(
                mode=ResponseFormatMode.JSON_SCHEMA,
                schema_name="d3.objective_clarification",
                schema_version="1.0",
                json_schema=schema,
                allow_json_mode_fallback=True,
            ),
        )
        if resp.parsed_json is None:
            raise RuntimeError(
                resp.error.message if resp.error is not None else "F2 clarification failed"
            )
        return ObjectiveClarificationResult.model_validate(dict(resp.parsed_json))
