"""
AegisAI — LLMOps Phase 7.6 EMA Baseline & Anomaly Engine Tests

Verifies:
- 7-day EMA formula precision on deterministic sequences
- 24-hour warm-up requirement (N < 24 -> is_warmed_up = False, no confidence)
- Steady-state convergence, sudden spikes, recovery curves
- Anomaly detection triggering ONLY when warm-up criteria are satisfied
"""

from __future__ import annotations

import pytest

from aegisai.llmops.alerting.baseline import EMABaselineCalculator
from aegisai.llmops.alerting.contracts import (
    AlertCondition,
    AlertRuleRecord,
    AlertSeverity,
    AlertType,
)
from aegisai.llmops.alerting.evaluator import AlertEvaluator


class TestEMABaselineAndAnomalyDetection:
    """Tests for EMA statistical baseline calculation and warm-up guards."""

    def test_ema_smoothing_factor_and_defaults(self) -> None:
        """Verify default alpha calculation for 7-day period (168 hours)."""
        calc = EMABaselineCalculator(periods=168, warmup_threshold=24)
        expected_alpha = 2.0 / (168 + 1)
        assert calc.alpha == pytest.approx(expected_alpha, abs=1e-6)
        assert calc.warmup_threshold == 24

    def test_ema_warmup_guard_sample_count(self) -> None:
        """Verify that series with N < 24 points are flagged as not warmed up."""
        calc = EMABaselineCalculator(periods=168, warmup_threshold=24)

        # 10 data points -> not warmed up
        seq_10 = [100.0] * 10
        state_10 = calc.compute_series_ema(seq_10)
        assert state_10 is not None
        assert state_10.sample_count == 10
        assert state_10.is_warmed_up is False

        # 24 data points -> exactly warmed up
        seq_24 = [100.0] * 24
        state_24 = calc.compute_series_ema(seq_24)
        assert state_24 is not None
        assert state_24.sample_count == 24
        assert state_24.is_warmed_up is True

    def test_ema_steady_state_and_step_spike_response(self) -> None:
        """Verify mathematical precision of recursive EMA updates during steady state and spikes."""
        alpha = 0.1
        calc = EMABaselineCalculator(alpha=alpha, warmup_threshold=24)

        # Initialize at 100.0
        state = calc.update_ema(None, 100.0)
        assert state.current_ema == 100.0
        assert state.sample_count == 1
        assert state.is_warmed_up is False

        # Add 23 more 100.0 observations -> exactly 24 samples
        for _ in range(23):
            state = calc.update_ema(state, 100.0)

        assert state.sample_count == 24
        assert state.current_ema == pytest.approx(100.0, abs=1e-5)
        assert state.is_warmed_up is True

        # Now introduce a sudden spike to 200.0:
        # new_ema = 0.1 * 200 + 0.9 * 100 = 20 + 90 = 110.0
        state_spike = calc.update_ema(state, 200.0)
        assert state_spike.current_ema == pytest.approx(110.0, abs=1e-5)
        assert state_spike.sample_count == 25

    def test_deviation_calculation_with_and_without_warmup(self) -> None:
        """Verify that deviation calculation requires a warmed-up baseline."""
        calc = EMABaselineCalculator(alpha=0.1, warmup_threshold=24)

        # Un-warmed baseline (10 samples)
        state_unwarmed = calc.compute_series_ema([100.0] * 10)
        abs_dev, pct_dev, is_confident = calc.calculate_deviation(150.0, state_unwarmed)
        assert is_confident is False
        assert abs_dev is None
        assert pct_dev is None

        # Warmed baseline (25 samples at 100.0)
        state_warmed = calc.compute_series_ema([100.0] * 25)
        abs_dev, pct_dev, is_confident = calc.calculate_deviation(150.0, state_warmed)
        assert is_confident is True
        assert abs_dev == pytest.approx(50.0, abs=1e-3)
        assert pct_dev == pytest.approx(50.0, abs=1e-3)

    def test_baseline_anomaly_rule_evaluation_warmup_guard(self) -> None:
        """Verify that AlertEvaluator does NOT fire baseline anomalies during warm-up."""
        evaluator = AlertEvaluator()
        calc = EMABaselineCalculator(alpha=0.1, warmup_threshold=24)

        rule = AlertRuleRecord(
            name="Latency Baseline Anomaly",
            alert_type=AlertType.LATENCY_ANOMALY,
            severity=AlertSeverity.HIGH,
            metric="latency_p95_ms",
            condition=AlertCondition.BASELINE_DEVIATION_PCT_GT,
            baseline_deviation_pct=50.0,  # Alert if > 50% above baseline
        )

        # 1. During warm-up (N=10), massive spike occurs (500ms vs 100ms baseline) -> NO ALERT
        state_cold = calc.compute_series_ema([100.0] * 10)
        res_cold = evaluator.evaluate_rule(
            rule=rule,
            metric_value=500.0,
            sample_count=50,
            is_sample_valid=True,
            baseline_state=state_cold,
        )
        assert res_cold.triggered is False
        assert "Baseline warm-up period not met" in res_cold.decision_reason

        # 2. After warm-up (N=25), 40% spike (140ms vs 100ms) -> Below 50% threshold -> NO ALERT
        state_warm = calc.compute_series_ema([100.0] * 25)
        res_warm_low = evaluator.evaluate_rule(
            rule=rule,
            metric_value=140.0,
            sample_count=50,
            is_sample_valid=True,
            baseline_state=state_warm,
        )
        assert res_warm_low.triggered is False
        assert "within allowed threshold" in res_warm_low.decision_reason

        # 3. After warm-up (N=25), 60% spike (160ms vs 100ms) -> Above 50% threshold -> TRIGGERED
        res_warm_high = evaluator.evaluate_rule(
            rule=rule,
            metric_value=160.0,
            sample_count=50,
            is_sample_valid=True,
            baseline_state=state_warm,
        )
        assert res_warm_high.triggered is True
        assert "deviates" in res_warm_high.decision_reason
        assert res_warm_high.deviation == pytest.approx(60.0, abs=1e-1)
