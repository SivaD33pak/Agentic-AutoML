"""Tests for E3.1 — Multi-Dimension Applicability Assessment & Bounded Influence (XIV-125)."""

from __future__ import annotations

import pytest

from agentic_automl.agents import PlanConstraints
from agentic_automl.memory import (
    EvaluationStage,
    EvidenceStrength,
    EvidenceType,
    ExperienceAwarePlanner,
    ExtractedKnowledgeItem,
    InfluenceLevel,
    KnowledgeCategory,
    MemoryPrivacyScope,
    RetrievedCase,
    SafeDatasetDescriptor,
)


def _desc(rows: int = 300) -> SafeDatasetDescriptor:
    return SafeDatasetDescriptor(
        dataset_id="ds_e31",
        dataset_version="v1",
        fingerprint_sha256="6" * 64,
        row_count=rows,
        column_count=8,
        numerical_count=6,
        categorical_count=1,
    )


def _case(run_id: str, rel: float) -> RetrievedCase:
    return RetrievedCase(
        run_id=run_id,
        task_type="binary_classification",
        lifecycle_status="COMPLETED",
        outcome_kind="success",
        dataset_id="ds_hist",
        dataset_version="v1",
        dataset_reference_available=True,
        privacy_scope=MemoryPrivacyScope.PRIVATE,
        relevance_score=rel,
        evidence_completeness=1.0,
        matches=("Exact task match", "Comparable scale"),
        mismatches=(),
        relevance_rationale="High structured similarity.",
    )


@pytest.mark.unit
def test_applicability_tiers_single_success_cap_and_conflict_handling() -> None:
    e3 = ExperienceAwarePlanner()
    desc = _desc()
    case_map = {"run_strong": _case("run_strong", 0.90), "run_weak": _case("run_weak", 0.30)}

    # 1. Recurring strong pattern -> STRONG influence
    strong_pat = ExtractedKnowledgeItem(
        experience_id="exp_strong",
        category=KnowledgeCategory.SUCCESSFUL_STRATEGY,
        evidence_type=EvidenceType.RECURRING_PATTERN,
        evidence_strength=EvidenceStrength.STRONG,
        title="Strong RF pattern",
        summary="RF performed well across 3 compatible runs.",
        estimator_id="clf_random_forest",
        applicable_task_types=("binary_classification",),
        observed_metric_name="f1",
        evaluation_stage=EvaluationStage.CROSS_VALIDATION,
        supporting_run_ids=("run_strong",),
        supporting_experiment_ids=("exp_1", "exp_2"),
        support_count=3,
    )
    app_strong = e3.assess_applicability(
        strong_pat, case_map=case_map, task_type="binary_classification", descriptor=desc
    )
    assert app_strong.recommended_influence == InfluenceLevel.STRONG
    assert app_strong.matches and app_strong.applicability_score >= 0.72

    # 2. Single observed success NEVER becomes STRONG / hard rule (capped at CAUTIOUS)
    single_obs = strong_pat.model_copy(
        update={
            "experience_id": "exp_single",
            "evidence_type": EvidenceType.OBSERVED_RESULT,
            "evidence_strength": EvidenceStrength.MODERATE,
            "support_count": 1,
            "supporting_experiment_ids": ("exp_1",),
        }
    )
    app_single = e3.assess_applicability(
        single_obs, case_map=case_map, task_type="binary_classification", descriptor=desc
    )
    assert app_single.recommended_influence == InfluenceLevel.CAUTIOUS

    # 3. Conflicting evidence reduces confidence and stays CAUTIOUS
    conflict_pat = strong_pat.model_copy(
        update={
            "experience_id": "exp_conflict",
            "evidence_strength": EvidenceStrength.CONFLICTING,
            "contradiction_count": 1,
            "contradictory_run_ids": ("run_fail",),
        }
    )
    app_conflict = e3.assess_applicability(
        conflict_pat, case_map=case_map, task_type="binary_classification", descriptor=desc
    )
    assert app_conflict.has_conflict is True
    assert app_conflict.recommended_influence == InfluenceLevel.CAUTIOUS
    assert app_conflict.confidence < app_strong.confidence

    # 4. Weak match or task/constraint mismatch -> IGNORE
    weak_item = single_obs.model_copy(
        update={
            "experience_id": "exp_weak",
            "evidence_strength": EvidenceStrength.WEAK,
            "supporting_run_ids": ("run_weak",),
        }
    )
    assert (
        e3.assess_applicability(
            weak_item, case_map=case_map, task_type="binary_classification", descriptor=desc
        ).recommended_influence
        == InfluenceLevel.IGNORE
    )
    assert (
        e3.assess_applicability(
            strong_pat,
            case_map=case_map,
            task_type="binary_classification",
            descriptor=desc,
            constraints=PlanConstraints(forbidden_estimators=("clf_random_forest",)),
        ).recommended_influence
        == InfluenceLevel.IGNORE
    )
    assert (
        e3.assess_applicability(
            strong_pat, case_map=case_map, task_type="regression", descriptor=desc
        ).recommended_influence
        == InfluenceLevel.IGNORE
    )
