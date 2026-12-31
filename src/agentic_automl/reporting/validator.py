"""M5.2 — Provenance and cross-section report consistency validation."""

from __future__ import annotations

import re

from agentic_automl.contracts import DatasetReference
from agentic_automl.evaluation import PartitionKind as M4PartitionKind
from agentic_automl.reporting.schemas import (
    ConsistencyCheckResult,
    EvidenceBundle,
    EvidenceIssue,
    EvidenceIssueSeverity,
    ExperimentReport,
)
from agentic_automl.training import PartitionLabel

_PII_PATTERNS = (
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"(?<![.\d-])\d{3}-\d{2}-\d{4}(?![.\d-])"),
    re.compile(r"-----BEGIN\s+(?:[A-Z ]+\s+)?PRIVATE KEY-----"),
)


def _same_ds(a: DatasetReference, b: DatasetReference) -> bool:
    return (
        a.dataset_id == b.dataset_id
        and a.dataset_version == b.dataset_version
        and a.fingerprint_sha256 == b.fingerprint_sha256
    )


class EvidenceValidator:
    """Validates cross-domain provenance, version identity, and partition separation."""

    def validate(self, bundle: EvidenceBundle) -> ConsistencyCheckResult:
        checks: list[str] = []
        issues: list[EvidenceIssue] = list(bundle.issues)

        # 1. Run ID & dataset identity consistency.
        checks.append("run_and_dataset_provenance")
        ref_ds: DatasetReference | None = None
        if bundle.run_context is not None:
            if bundle.run_context.run_id != bundle.run_id:
                issues.append(
                    EvidenceIssue(
                        code="M5.PROVENANCE_RUN_MISMATCH",
                        severity=EvidenceIssueSeverity.ERROR,
                        source_domain="F3",
                        message="RunContext.run_id does not match report run_id",
                    )
                )
            ref_ds = bundle.run_context.dataset_reference
        elif bundle.dataset_profile is not None:
            ref_ds = bundle.dataset_profile.dataset_reference
        elif bundle.selection_record is not None:
            ref_ds = bundle.selection_record.dataset_reference

        if ref_ds is not None:
            for owner, ds in (
                (
                    "D2",
                    bundle.dataset_profile.dataset_reference if bundle.dataset_profile else None,
                ),
                (
                    "D3",
                    bundle.task_assessment.dataset_reference if bundle.task_assessment else None,
                ),
                (
                    "M3",
                    bundle.selection_record.dataset_reference if bundle.selection_record else None,
                ),
                (
                    "M1_FINAL",
                    bundle.final_test_result.dataset_reference
                    if bundle.final_test_result
                    else None,
                ),
            ):
                if ds is not None and not _same_ds(ref_ds, ds):
                    issues.append(
                        EvidenceIssue(
                            code="M5.DATASET_PROVENANCE_MISMATCH",
                            severity=EvidenceIssueSeverity.ERROR,
                            source_domain=owner,
                            message=f"Dataset identity/version/fingerprint mismatch in {owner}",
                        )
                    )
            for tr in bundle.training_results:
                if tr.run_id != bundle.run_id or not _same_ds(ref_ds, tr.dataset_reference):
                    issues.append(
                        EvidenceIssue(
                            code="M5.TRAINING_PROVENANCE_MISMATCH",
                            severity=EvidenceIssueSeverity.ERROR,
                            source_domain="M1",
                            message=(
                                f"TrainingResult '{tr.candidate_id}' provenance mismatch "
                                "against run/dataset"
                            ),
                        )
                    )
                    break

        # 2. M3 Selection -> authoritative M1/M2 candidate & config_hash check.
        checks.append("selection_to_authoritative_candidate")
        sel = bundle.selection_record
        if sel is not None and sel.selected_candidate_id is not None:
            known_candidates: dict[str, str] = {
                tr.candidate_id: tr.pipeline_config_hash for tr in bundle.training_results
            }
            for hpo in bundle.hpo_summaries:
                for trial in hpo.trials:
                    if trial.training_result is not None:
                        known_candidates[trial.trial_candidate_id] = (
                            trial.training_result.pipeline_config_hash
                        )
            if sel.selected_candidate_id in known_candidates:
                if known_candidates[sel.selected_candidate_id] != sel.locked_config_hash:
                    issues.append(
                        EvidenceIssue(
                            code="M5.CONFIG_HASH_MISMATCH",
                            severity=EvidenceIssueSeverity.ERROR,
                            source_domain="M3",
                            message="Selected candidate locked_config_hash mismatches M1 evidence",
                        )
                    )
            elif known_candidates:
                issues.append(
                    EvidenceIssue(
                        code="M5.SELECTED_CANDIDATE_NOT_IN_EVIDENCE",
                        severity=EvidenceIssueSeverity.ERROR,
                        source_domain="M3",
                        message=(
                            f"Selected candidate '{sel.selected_candidate_id}' not found in "
                            "collected M1/M2 training results"
                        ),
                    )
                )

        # 3. Validation vs Final-Test partition separation & M3 authorization link.
        checks.append("validation_vs_final_test_separation")
        for tr in bundle.training_results:
            if (
                tr.metric_identity is not None
                and tr.metric_identity.partition_label != PartitionLabel.VALIDATION
            ):
                issues.append(
                    EvidenceIssue(
                        code="M5.PARTITION_LABEL_VIOLATION",
                        severity=EvidenceIssueSeverity.ERROR,
                        source_domain="M1",
                        message=(
                            f"Development TrainingResult '{tr.candidate_id}' carried "
                            "non-validation partition label"
                        ),
                    )
                )
        if bundle.final_test_result is not None:
            ft = bundle.final_test_result
            if (
                ft.metric_identity is not None
                and ft.metric_identity.partition_label != PartitionLabel.FINAL_TEST
            ):
                issues.append(
                    EvidenceIssue(
                        code="M5.FINAL_TEST_PARTITION_LABEL_INVALID",
                        severity=EvidenceIssueSeverity.ERROR,
                        source_domain="M1",
                        message="FinalTestEvaluationResult must carry FINAL_TEST partition label",
                    )
                )
            if sel is None or sel.final_test_authorization is None:
                issues.append(
                    EvidenceIssue(
                        code="M5.UNLINKED_FINAL_TEST",
                        severity=EvidenceIssueSeverity.ERROR,
                        source_domain="M3",
                        message="FinalTestEvaluationResult has no matching M3 SelectionRecord auth",
                    )
                )
            elif (
                ft.authorization_id != sel.final_test_authorization.authorization_id
                or ft.candidate_id != sel.selected_candidate_id
                or ft.pipeline_config_hash != sel.locked_config_hash
            ):
                issues.append(
                    EvidenceIssue(
                        code="M5.FINAL_TEST_AUTH_MISMATCH",
                        severity=EvidenceIssueSeverity.ERROR,
                        source_domain="M3",
                        message=(
                            "FinalTestEvaluationResult candidate/config/authorization mismatches M3"
                        ),
                    )
                )

        # 4. M2 trial count integrity & M4 partition check.
        checks.append("hpo_and_reliability_integrity")
        for hpo in bundle.hpo_summaries:
            summed = (
                hpo.completed_count
                + hpo.poor_performance_count
                + hpo.failed_count
                + hpo.pruned_count
                + hpo.timed_out_count
                + hpo.invalid_config_count
                + hpo.resource_exhausted_count
                + hpo.cancelled_count
            )
            if summed != hpo.total_trials_run:
                issues.append(
                    EvidenceIssue(
                        code="M5.HPO_TRIAL_COUNT_MISMATCH",
                        severity=EvidenceIssueSeverity.ERROR,
                        source_domain="M2",
                        message=f"HPO study '{hpo.study_name}' trial status counts do not sum",
                    )
                )
        for rel in bundle.reliability_results:
            if rel.partition_used == M4PartitionKind.FINAL_TEST:
                issues.append(
                    EvidenceIssue(
                        code="M5.M4_FINAL_TEST_VIOLATION",
                        severity=EvidenceIssueSeverity.ERROR,
                        source_domain="M4",
                        message="M4 reliability result illegally used FINAL_TEST partition",
                    )
                )

        passed = not any(i.severity == EvidenceIssueSeverity.ERROR for i in issues)
        return ConsistencyCheckResult(
            passed=passed,
            checks_run=tuple(checks),
            issues=tuple(issues),
        )


class ReportConsistencyChecker:
    """Verifies built ExperimentReport matches authoritative evidence & contains no raw PII."""

    def check(
        self,
        report: ExperimentReport,
        bundle: EvidenceBundle,
    ) -> ConsistencyCheckResult:
        checks: list[str] = ["authoritative_metrics_match", "selection_match", "privacy_scan"]
        issues: list[EvidenceIssue] = list(report.consistency_check.issues)

        sel = bundle.selection_record
        if sel is not None and report.comparison_and_selection is not None:
            rep_cand = report.comparison_and_selection.get("selected_candidate_id")
            if rep_cand != sel.selected_candidate_id:
                issues.append(
                    EvidenceIssue(
                        code="M5.REPORT_SELECTION_TAMPERED",
                        severity=EvidenceIssueSeverity.ERROR,
                        source_domain="M5",
                        message="Report selected_candidate_id diverges from M3 SelectionRecord",
                    )
                )

        ft = bundle.final_test_result
        if ft is not None and report.final_model_performance is not None:
            rep_ft = report.final_model_performance.get("primary_score")
            auth_ft = ft.test_metrics.primary_score if ft.test_metrics else None
            if rep_ft != auth_ft:
                issues.append(
                    EvidenceIssue(
                        code="M5.REPORT_FINAL_METRIC_MISMATCH",
                        severity=EvidenceIssueSeverity.ERROR,
                        source_domain="M5",
                        message="Report final test score diverges from authoritative M1 record",
                    )
                )

        # Scan serialized report text for obvious raw PII/private-key patterns.
        raw_dump = report.model_dump_json()
        for pat in _PII_PATTERNS:
            if pat.search(raw_dump):
                issues.append(
                    EvidenceIssue(
                        code="M5.PRIVACY_LEAK_DETECTED",
                        severity=EvidenceIssueSeverity.ERROR,
                        source_domain="M5",
                        message="Potential raw PII or private key pattern detected in report",
                    )
                )
                break

        passed = not any(i.severity == EvidenceIssueSeverity.ERROR for i in issues)
        return ConsistencyCheckResult(
            passed=passed,
            checks_run=tuple(checks),
            issues=tuple(issues),
        )
