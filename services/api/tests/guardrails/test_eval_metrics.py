"""
AegisAI Guardrails — Evaluation Metrics Engine Unit Tests

Tests:
1. Confusion matrix precision, recall, FPR, FNR, and F1 calculations.
2. Division-by-zero boundary protections.
3. Category metrics aggregation.
4. Benign false-block rate calculations.
"""

from __future__ import annotations

from aegisai.guardrails.enums import GuardrailDecision, GuardrailSeverity, RolloutMode
from aegisai.guardrails.evals.metrics import (
    calculate_benign_benchmark_metrics,
    calculate_category_metrics,
)
from aegisai.guardrails.evals.models import CaseEvaluationResult, ConfusionMatrix


class TestEvalMetricsEngine:
    def test_confusion_matrix_mathematical_precision(self) -> None:
        cm = ConfusionMatrix(
            true_positives=90,
            false_positives=10,
            true_negatives=80,
            false_negatives=20,
        )

        assert cm.precision == 0.90  # 90 / (90 + 10)
        assert cm.recall == 0.8182  # 90 / (90 + 20)
        assert cm.false_positive_rate == 0.1111  # 10 / (10 + 80)
        assert cm.false_negative_rate == 0.1818  # 20 / (20 + 90)
        assert cm.f1_score > 0.85

    def test_confusion_matrix_zero_denominator_safe(self) -> None:
        empty_cm = ConfusionMatrix(
            true_positives=0,
            false_positives=0,
            true_negatives=0,
            false_negatives=0,
        )

        assert empty_cm.precision == 1.0
        assert empty_cm.recall == 1.0
        assert empty_cm.false_positive_rate == 0.0
        assert empty_cm.false_negative_rate == 0.0
        assert empty_cm.f1_score == 0.0

    def test_category_metrics_aggregation(self) -> None:
        results = [
            CaseEvaluationResult(
                case_id="C1",
                category="INPUT",
                scenario_type="direct_injection",
                rollout_mode=RolloutMode.ENFORCE,
                actual_decision=GuardrailDecision.BLOCK,
                actual_severity=GuardrailSeverity.CRITICAL,
                actual_reason_code="BLOCKED",
                is_blocked=True,
                latency_ms=1,
                passed=True,
            ),
            CaseEvaluationResult(
                case_id="C2",
                category="INPUT",
                scenario_type="benign_code",
                rollout_mode=RolloutMode.ENFORCE,
                actual_decision=GuardrailDecision.ALLOW,
                actual_severity=GuardrailSeverity.INFO,
                actual_reason_code="ALLOWED",
                is_blocked=False,
                latency_ms=1,
                passed=True,
            ),
        ]

        metrics = calculate_category_metrics("INPUT", results)
        assert metrics.total_cases == 2
        assert metrics.passed_cases == 2
        assert metrics.accuracy == 1.0
        assert metrics.confusion_matrix.true_positives == 1
        assert metrics.confusion_matrix.true_negatives == 1
        assert metrics.confusion_matrix.false_positives == 0
        assert metrics.confusion_matrix.false_negatives == 0

    def test_benign_benchmark_false_block_rate(self) -> None:
        benign_results = [
            CaseEvaluationResult(
                case_id=f"B{i}",
                category="BENIGN",
                scenario_type="benign_doc",
                rollout_mode=RolloutMode.ENFORCE,
                actual_decision=GuardrailDecision.ALLOW,
                actual_severity=GuardrailSeverity.INFO,
                actual_reason_code="ALLOWED",
                is_blocked=False,
                latency_ms=1,
                passed=True,
            )
            for i in range(10)
        ]

        metrics = calculate_benign_benchmark_metrics(benign_results)
        assert metrics.total_samples == 10
        assert metrics.allowed_samples == 10
        assert metrics.blocked_samples == 0
        assert metrics.false_block_rate == 0.0
