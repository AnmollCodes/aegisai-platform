"""
AegisAI — LLMOps Variant Comparison Engine

Compares Baseline vs Candidate evaluation metrics, computing absolute/relative deltas,
directionality assessments, and statistical validity checks.
"""

from __future__ import annotations

from datetime import UTC, datetime

from aegisai.llmops.evals.contracts import (
    MetricComparisonResult,
    MetricDirection,
    TypedMetricRecord,
    VariantComparisonResult,
)


class VariantComparator:
    """Compares metrics between baseline and candidate evaluation runs."""

    def compare(
        self,
        experiment_id: str,
        baseline_variant_id: str,
        candidate_variant_id: str,
        baseline_metrics: list[TypedMetricRecord],
        candidate_metrics: list[TypedMetricRecord],
    ) -> VariantComparisonResult:
        """Compare all matching metrics between baseline and candidate."""
        base_map = {m.metric_name: m for m in baseline_metrics}
        cand_map = {m.metric_name: m for m in candidate_metrics}

        comparisons: list[MetricComparisonResult] = []
        improvements = 0
        regressions = 0

        # Compare metrics present in either or both
        all_metric_names = sorted(set(base_map.keys()).union(cand_map.keys()))

        for name in all_metric_names:
            base = base_map.get(name)
            cand = cand_map.get(name)

            if base is None or cand is None:
                continue

            delta_abs = cand.metric_value - base.metric_value
            delta_rel_pct: float | None = None
            if abs(base.metric_value) > 1e-9:
                delta_rel_pct = (delta_abs / abs(base.metric_value)) * 100.0

            # Direction assessment
            if cand.direction == MetricDirection.HIGHER_IS_BETTER:
                is_improvement = cand.metric_value > base.metric_value
                is_regression = cand.metric_value < base.metric_value
            elif cand.direction == MetricDirection.LOWER_IS_BETTER:
                is_improvement = cand.metric_value < base.metric_value
                is_regression = cand.metric_value > base.metric_value
            elif cand.direction == MetricDirection.MUST_EQUAL_ZERO:
                is_improvement = cand.metric_value == 0.0 and base.metric_value != 0.0
                is_regression = cand.metric_value > 0.0
            else:
                is_improvement = False
                is_regression = False

            if is_improvement:
                improvements += 1
            elif is_regression:
                regressions += 1

            stat_valid = (base.sample_count >= 30) and (cand.sample_count >= 30)

            comparisons.append(
                MetricComparisonResult(
                    dimension=cand.dimension,
                    metric_name=name,
                    baseline_value=base.metric_value,
                    candidate_value=cand.metric_value,
                    delta_absolute=delta_abs,
                    delta_relative_pct=delta_rel_pct,
                    direction=cand.direction,
                    is_improvement=is_improvement,
                    is_statistically_valid=stat_valid,
                )
            )

        if regressions > 0:
            summary = (
                f"CANDIDATE_REGRESSED ({regressions} regressions, {improvements} improvements)"
            )
        elif improvements > 0:
            summary = f"CANDIDATE_IMPROVED ({improvements} improvements, 0 regressions)"
        else:
            summary = "NO_SIGNIFICANT_CHANGE"

        return VariantComparisonResult(
            experiment_id=experiment_id,
            baseline_variant_id=baseline_variant_id,
            candidate_variant_id=candidate_variant_id,
            metrics_comparison=comparisons,
            summary_verdict=summary,
            timestamp=datetime.now(UTC),
        )
