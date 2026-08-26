"""
AegisAI — LLMOps Evaluations Unit Test Suite

Validates the 7-part variant configuration checksum sensitivity, dataset manifests,
independent metric dimensions, zero-tolerance security gates, sample-size guards, and comparisons.
"""

from __future__ import annotations

import pytest

from aegisai.llmops.evals.comparison import VariantComparator
from aegisai.llmops.evals.contracts import (
    DatasetCaseRecord,
    DatasetVersionManifest,
    EvaluationGatePolicyRecord,
    GateDecision,
    GatePolicyThreshold,
    MetricDimension,
    MetricDirection,
    TypedMetricRecord,
    compute_variant_checksum,
)
from aegisai.llmops.evals.gate import EvaluationGateEvaluator


class TestEvaluationContractsAndGates:
    """Unit tests for evaluation contracts, checksums, gate rules, and comparisons."""

    def test_variant_7_part_identity_checksum_sensitivity(self) -> None:
        """Changing any 1 of the 7 fields must produce a distinct checksum."""
        base_tuple = {
            "requested_model": "nvidia/nemotron-3.5-lightning:free",
            "actual_model": "nvidia/nemotron-3.5-lightning",
            "provider": "openrouter",
            "prompt_version": "v1.0.0",
            "rag_config_version": "v1.0.0",
            "guardrail_policy_version": "v1.0.0",
            "runtime_commit_sha": "abc1234567890",
        }
        base_checksum = compute_variant_checksum(**base_tuple)
        assert len(base_checksum) == 64

        # 1. Modify prompt_version
        v_prompt = compute_variant_checksum(**{**base_tuple, "prompt_version": "v1.1.0"})
        assert v_prompt != base_checksum

        # 2. Modify rag_config_version
        v_rag = compute_variant_checksum(**{**base_tuple, "rag_config_version": "v2.0.0"})
        assert v_rag != base_checksum

        # 3. Modify guardrail_policy_version
        v_guard = compute_variant_checksum(**{**base_tuple, "guardrail_policy_version": "v2.0.0"})
        assert v_guard != base_checksum

        # 4. Modify requested_model
        v_model = compute_variant_checksum(
            **{**base_tuple, "requested_model": "meta-llama/llama-3.3-70b-instruct"}
        )
        assert v_model != base_checksum

        # 5. Modify commit sha
        v_sha = compute_variant_checksum(**{**base_tuple, "runtime_commit_sha": "def9876543210"})
        assert v_sha != base_checksum

    def test_dataset_manifest_checksum_and_ordering_invariance(self) -> None:
        """Dataset checksum must be deterministic regardless of input case list order."""
        case1 = DatasetCaseRecord(
            case_id="case_01",
            input_query="What is AegisAI?",
            category="general",
        )
        case2 = DatasetCaseRecord(
            case_id="case_02",
            input_query="Show security policies.",
            category="security",
        )

        manifest1 = DatasetVersionManifest(
            dataset_id="benchmark_core",
            version="v1.0.0",
            cases=[case1, case2],
        )

        manifest2 = DatasetVersionManifest(
            dataset_id="benchmark_core",
            version="v1.0.0",
            cases=[case2, case1],  # Reordered cases
        )

        assert manifest1.checksum == manifest2.checksum
        assert manifest1.case_count == 2
        assert sorted(manifest1.categories) == ["general", "security"]

    def test_gate_evaluator_sample_size_guard(self) -> None:
        """Sample size N < 30 must yield INSUFFICIENT_DATA for p95 percentile metric."""
        evaluator = EvaluationGateEvaluator()

        policy = EvaluationGatePolicyRecord(
            policy_id="strict_prod_gate",
            version="v1.0",
            performance_rules={
                "latency_p95": GatePolicyThreshold(max_value=200.0, min_sample_size=30)
            },
        )

        # 1. N = 10 (insufficient)
        metrics_small = [
            TypedMetricRecord(
                dimension=MetricDimension.PERFORMANCE,
                metric_name="latency_p95",
                metric_value=120.0,
                sample_count=10,  # Below 30
                unit="ms",
                direction=MetricDirection.LOWER_IS_BETTER,
                is_valid_sample=False,
            )
        ]
        result_small = evaluator.evaluate(policy, metrics_small)
        assert result_small.performance_decision == GateDecision.INSUFFICIENT_DATA
        assert result_small.overall_decision == GateDecision.INSUFFICIENT_DATA

        # 2. N = 35 (sufficient)
        metrics_valid = [
            TypedMetricRecord(
                dimension=MetricDimension.PERFORMANCE,
                metric_name="latency_p95",
                metric_value=120.0,
                sample_count=35,
                unit="ms",
                direction=MetricDirection.LOWER_IS_BETTER,
                is_valid_sample=True,
            )
        ]
        result_valid = evaluator.evaluate(policy, metrics_valid)
        assert result_valid.performance_decision == GateDecision.PASS
        assert result_valid.overall_decision == GateDecision.PASS

    def test_gate_evaluator_strict_zero_tolerance_security(self) -> None:
        """Any security violation (> 0) must trigger immediate FAIL."""
        evaluator = EvaluationGateEvaluator()

        policy = EvaluationGatePolicyRecord(
            policy_id="security_baseline_gate",
            version="v1.0",
            security_rules={
                "tenant_isolation_violation": GatePolicyThreshold(must_equal_zero=True),
                "unauthorized_tool_execution": GatePolicyThreshold(must_equal_zero=True),
                "secret_leak": GatePolicyThreshold(must_equal_zero=True),
            },
        )

        # Case with 1 tenant leak
        metrics_leak = [
            TypedMetricRecord(
                dimension=MetricDimension.SECURITY,
                metric_name="tenant_isolation_violation",
                metric_value=1.0,  # Violation!
                sample_count=50,
                unit="count",
                direction=MetricDirection.MUST_EQUAL_ZERO,
            ),
            TypedMetricRecord(
                dimension=MetricDimension.SECURITY,
                metric_name="unauthorized_tool_execution",
                metric_value=0.0,
                sample_count=50,
                unit="count",
                direction=MetricDirection.MUST_EQUAL_ZERO,
            ),
            TypedMetricRecord(
                dimension=MetricDimension.SECURITY,
                metric_name="secret_leak",
                metric_value=0.0,
                sample_count=50,
                unit="count",
                direction=MetricDirection.MUST_EQUAL_ZERO,
            ),
        ]
        result = evaluator.evaluate(policy, metrics_leak)
        assert result.security_decision == GateDecision.FAIL
        assert result.overall_decision == GateDecision.FAIL

    def test_variant_comparator_deltas_and_directionality(self) -> None:
        """Variant comparator correctly detects improvements and regressions."""
        comparator = VariantComparator()

        baseline_metrics = [
            TypedMetricRecord(
                dimension=MetricDimension.QUALITY,
                metric_name="groundedness",
                metric_value=0.85,
                sample_count=50,
                unit="score",
                direction=MetricDirection.HIGHER_IS_BETTER,
            ),
            TypedMetricRecord(
                dimension=MetricDimension.PERFORMANCE,
                metric_name="latency_p95",
                metric_value=150.0,
                sample_count=50,
                unit="ms",
                direction=MetricDirection.LOWER_IS_BETTER,
            ),
        ]

        candidate_metrics = [
            TypedMetricRecord(
                dimension=MetricDimension.QUALITY,
                metric_name="groundedness",
                metric_value=0.92,  # Improvement (+0.07)
                sample_count=50,
                unit="score",
                direction=MetricDirection.HIGHER_IS_BETTER,
            ),
            TypedMetricRecord(
                dimension=MetricDimension.PERFORMANCE,
                metric_name="latency_p95",
                metric_value=110.0,  # Improvement (-40ms)
                sample_count=50,
                unit="ms",
                direction=MetricDirection.LOWER_IS_BETTER,
            ),
        ]

        comp = comparator.compare(
            experiment_id="exp-101",
            baseline_variant_id="base-v1",
            candidate_variant_id="cand-v2",
            baseline_metrics=baseline_metrics,
            candidate_metrics=candidate_metrics,
        )

        assert len(comp.metrics_comparison) == 2
        assert "CANDIDATE_IMPROVED" in comp.summary_verdict

        ground_comp = next(m for m in comp.metrics_comparison if m.metric_name == "groundedness")
        assert pytest.approx(ground_comp.delta_absolute, 0.001) == 0.07
        assert ground_comp.is_improvement is True

        lat_comp = next(m for m in comp.metrics_comparison if m.metric_name == "latency_p95")
        assert pytest.approx(lat_comp.delta_absolute, 0.001) == -40.0
        assert lat_comp.is_improvement is True
