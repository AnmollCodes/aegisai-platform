"""
AegisAI — LLMOps Evaluation Gate Policy Engine

Evaluates multi-dimensional metric aggregates against declarative gate thresholds,
enforcing strict zero-tolerance security rules and sample-size guards (N >= 30).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from aegisai.llmops.evals.contracts import (
    EvaluationGatePolicyRecord,
    GateDecision,
    GateEvaluationResult,
    GatePolicyThreshold,
    MetricDimension,
    TypedMetricRecord,
)
from aegisai.logging import get_logger

logger = get_logger(__name__)


class EvaluationGateEvaluator:
    """Evaluates metrics against an EvaluationGatePolicy."""

    def evaluate(
        self,
        policy: EvaluationGatePolicyRecord,
        metrics: list[TypedMetricRecord],
    ) -> GateEvaluationResult:
        """Evaluate typed metrics across all dimensions against the policy rules."""
        metrics_by_name = {m.metric_name: m for m in metrics}

        quality_decision, quality_details = self._eval_dimension(
            MetricDimension.QUALITY, policy.quality_rules, metrics_by_name
        )
        security_decision, security_details = self._eval_dimension(
            MetricDimension.SECURITY, policy.security_rules, metrics_by_name
        )
        performance_decision, performance_details = self._eval_dimension(
            MetricDimension.PERFORMANCE, policy.performance_rules, metrics_by_name
        )
        economics_decision, economics_details = self._eval_dimension(
            MetricDimension.ECONOMICS, policy.economics_rules, metrics_by_name
        )
        reliability_decision, reliability_details = self._eval_dimension(
            MetricDimension.RELIABILITY, policy.reliability_rules, metrics_by_name
        )

        dimension_decisions = [
            quality_decision,
            security_decision,
            performance_decision,
            economics_decision,
            reliability_decision,
        ]

        # Overall decision computation:
        # 1. Any FAIL -> FAIL
        # 2. Any INSUFFICIENT_DATA -> INSUFFICIENT_DATA
        # 3. All non-NA are PASS -> PASS
        # 4. Otherwise NOT_APPLICABLE
        if any(d == GateDecision.FAIL for d in dimension_decisions):
            overall_decision = GateDecision.FAIL
        elif any(d == GateDecision.INSUFFICIENT_DATA for d in dimension_decisions):
            overall_decision = GateDecision.INSUFFICIENT_DATA
        elif all(
            d in (GateDecision.PASS, GateDecision.NOT_APPLICABLE) for d in dimension_decisions
        ) and any(d == GateDecision.PASS for d in dimension_decisions):
            overall_decision = GateDecision.PASS
        else:
            overall_decision = GateDecision.NOT_APPLICABLE

        details: dict[str, Any] = {
            "quality": quality_details,
            "security": security_details,
            "performance": performance_details,
            "economics": economics_details,
            "reliability": reliability_details,
        }

        logger.info(
            "llmops_gate_policy_evaluated",
            policy_id=policy.policy_id,
            version=policy.version,
            overall=overall_decision.value,
            quality=quality_decision.value,
            security=security_decision.value,
            perf=performance_decision.value,
            econ=economics_decision.value,
            rel=reliability_decision.value,
        )

        return GateEvaluationResult(
            gate_policy_id=policy.policy_id,
            gate_policy_version=policy.version,
            overall_decision=overall_decision,
            quality_decision=quality_decision,
            security_decision=security_decision,
            performance_decision=performance_decision,
            economics_decision=economics_decision,
            reliability_decision=reliability_decision,
            dimension_details=details,
            evaluated_at=datetime.now(UTC),
        )

    def _eval_dimension(
        self,
        dimension: MetricDimension,
        rules: dict[str, GatePolicyThreshold],
        metrics: dict[str, TypedMetricRecord],
    ) -> tuple[GateDecision, dict[str, Any]]:
        if not rules:
            return GateDecision.NOT_APPLICABLE, {"status": "NO_RULES_DEFINED"}

        rule_results: dict[str, Any] = {}
        has_failure = False
        has_insufficient_data = False

        for metric_name, threshold in rules.items():
            metric = metrics.get(metric_name)
            if metric is None or not metric.is_valid_sample:
                if threshold.allow_insufficient_data:
                    rule_results[metric_name] = {
                        "decision": GateDecision.NOT_APPLICABLE.value,
                        "reason": "Metric not valid/present, allowed by policy threshold",
                    }
                else:
                    rule_results[metric_name] = {
                        "decision": GateDecision.INSUFFICIENT_DATA.value,
                        "reason": "Metric not present or marked invalid sample in evaluation",
                    }
                    has_insufficient_data = True
                continue

            # Check sample-size guard
            if metric.sample_count < threshold.min_sample_size:
                if threshold.allow_insufficient_data:
                    rule_results[metric_name] = {
                        "decision": GateDecision.NOT_APPLICABLE.value,
                        "sample_count": metric.sample_count,
                        "min_required": threshold.min_sample_size,
                        "reason": "Sample size below minimum, tolerated by rule",
                    }
                else:
                    rule_results[metric_name] = {
                        "decision": GateDecision.INSUFFICIENT_DATA.value,
                        "sample_count": metric.sample_count,
                        "min_required": threshold.min_sample_size,
                        "reason": (
                            f"Sample size N={metric.sample_count} < {threshold.min_sample_size}"
                        ),
                    }
                    has_insufficient_data = True
                continue

            # Must equal zero check (strict security / regression check)
            if threshold.must_equal_zero and metric.metric_value != 0.0:
                rule_results[metric_name] = {
                    "decision": GateDecision.FAIL.value,
                    "value": metric.metric_value,
                    "expected": 0.0,
                    "reason": f"Metric {metric_name} value {metric.metric_value} != 0.0",
                }
                has_failure = True
                continue

            # Min value check
            if threshold.min_value is not None and metric.metric_value < threshold.min_value:
                rule_results[metric_name] = {
                    "decision": GateDecision.FAIL.value,
                    "value": metric.metric_value,
                    "min_value": threshold.min_value,
                    "reason": (
                        f"Metric {metric_name} value {metric.metric_value} < "
                        f"min {threshold.min_value}"
                    ),
                }
                has_failure = True
                continue

            # Max value check
            if threshold.max_value is not None and metric.metric_value > threshold.max_value:
                rule_results[metric_name] = {
                    "decision": GateDecision.FAIL.value,
                    "value": metric.metric_value,
                    "max_value": threshold.max_value,
                    "reason": (
                        f"Metric {metric_name} value {metric.metric_value} > "
                        f"max {threshold.max_value}"
                    ),
                }
                has_failure = True
                continue

            # Metric passed
            rule_results[metric_name] = {
                "decision": GateDecision.PASS.value,
                "value": metric.metric_value,
                "sample_count": metric.sample_count,
            }

        if has_failure:
            decision = GateDecision.FAIL
        elif has_insufficient_data:
            decision = GateDecision.INSUFFICIENT_DATA
        else:
            decision = GateDecision.PASS

        return decision, rule_results
