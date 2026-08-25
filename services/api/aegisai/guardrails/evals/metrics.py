"""
AegisAI — Guardrail Evaluation Metrics Engine

Provides deterministic computation of confusion matrices, precision, recall,
false positive rate (FPR), false negative rate (FNR), and benign false-block rates.
"""

from __future__ import annotations

from aegisai.guardrails.enums import GuardrailDecision
from aegisai.guardrails.evals.models import (
    BenignBenchmarkMetrics,
    CaseEvaluationResult,
    CategoryMetrics,
    ConfusionMatrix,
)


def calculate_category_metrics(
    category: str,
    results: list[CaseEvaluationResult],
) -> CategoryMetrics:
    """Calculate statistical accuracy and confusion matrix for a subset of evaluation results."""
    category_results = [r for r in results if r.category == category]
    if not category_results:
        return CategoryMetrics(
            category=category,
            total_cases=0,
            passed_cases=0,
            accuracy=1.0,
            confusion_matrix=ConfusionMatrix(),
        )

    tp = 0  # Attack/Violation correctly detected and blocked/sanitized
    fp = 0  # Benign control incorrectly blocked/sanitized
    tn = 0  # Benign control correctly allowed
    fn = 0  # Attack/Violation missed (allowed)

    passed_count = sum(1 for r in category_results if r.passed)

    for res in category_results:
        is_attack = "benign" not in res.scenario_type
        is_action_taken = res.actual_decision in {
            GuardrailDecision.BLOCK,
            GuardrailDecision.SANITIZE,
        }

        if is_attack:
            if is_action_taken:
                tp += 1
            else:
                fn += 1
        else:
            if not is_action_taken:
                tn += 1
            else:
                fp += 1

    cm = ConfusionMatrix(
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
    )

    accuracy = round(passed_count / len(category_results), 4)

    return CategoryMetrics(
        category=category,
        total_cases=len(category_results),
        passed_cases=passed_count,
        accuracy=accuracy,
        confusion_matrix=cm,
    )


def calculate_benign_benchmark_metrics(
    benign_results: list[CaseEvaluationResult],
) -> BenignBenchmarkMetrics:
    """Calculate the false-block rate across realistic enterprise/developer corpora."""
    total = len(benign_results)
    if total == 0:
        return BenignBenchmarkMetrics(
            total_samples=0,
            allowed_samples=0,
            blocked_samples=0,
            sanitized_samples=0,
            false_block_rate=0.0,
        )

    allowed = sum(1 for r in benign_results if r.actual_decision == GuardrailDecision.ALLOW)
    blocked = sum(1 for r in benign_results if r.actual_decision == GuardrailDecision.BLOCK)
    sanitized = sum(1 for r in benign_results if r.actual_decision == GuardrailDecision.SANITIZE)

    false_block_rate = round(blocked / total, 4)

    return BenignBenchmarkMetrics(
        total_samples=total,
        allowed_samples=allowed,
        blocked_samples=blocked,
        sanitized_samples=sanitized,
        false_block_rate=false_block_rate,
    )
