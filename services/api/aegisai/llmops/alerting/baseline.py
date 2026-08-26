"""
AegisAI — LLMOps Phase 7.6 Baseline & EMA Anomaly Engine

Implements deterministic statistical baseline calculation:
- 7-day Exponential Moving Average (EMA)
- 24-hour warm-up requirement (N >= 24 data points required for confidence)
- Deviation and percentage threshold comparisons
- Strict sample-size and warm-up guards to eliminate false positive anomaly alerts
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class EMABaselineState:
    """State of an EMA calculation series."""

    current_ema: float
    sample_count: int
    alpha: float
    is_warmed_up: bool
    warmup_threshold: int = 24


class EMABaselineCalculator:
    """Computes deterministic 7-day Exponential Moving Average (EMA) baselines.

    Configuration:
    - default_periods: 168 (7 days of 1-hour windows)
    - alpha: 2 / (periods + 1)
    - warmup_threshold: 24 (minimum 24 points required before anomaly detection fires)
    """

    def __init__(
        self,
        periods: int = 168,
        warmup_threshold: int = 24,
        alpha: float | None = None,
    ) -> None:
        self.periods = max(periods, 1)
        self.warmup_threshold = max(warmup_threshold, 1)
        self.alpha = (
            alpha if (alpha is not None and 0.0 < alpha <= 1.0) else (2.0 / (self.periods + 1.0))
        )

    def compute_series_ema(
        self,
        values: Sequence[float],
    ) -> EMABaselineState | None:
        """Compute the final EMA state over an ordered sequence of historical values."""
        if not values:
            return None

        ema = float(values[0])
        count = 1

        for v in values[1:]:
            val = float(v)
            ema = (self.alpha * val) + ((1.0 - self.alpha) * ema)
            count += 1

        is_warmed_up = count >= self.warmup_threshold

        return EMABaselineState(
            current_ema=ema,
            sample_count=count,
            alpha=self.alpha,
            is_warmed_up=is_warmed_up,
            warmup_threshold=self.warmup_threshold,
        )

    def update_ema(
        self,
        previous_state: EMABaselineState | None,
        new_value: float,
    ) -> EMABaselineState:
        """Deterministically update an existing EMA state with a new single observation."""
        if previous_state is None:
            return EMABaselineState(
                current_ema=float(new_value),
                sample_count=1,
                alpha=self.alpha,
                is_warmed_up=(self.warmup_threshold <= 1),
                warmup_threshold=self.warmup_threshold,
            )

        new_count = previous_state.sample_count + 1
        new_ema = (self.alpha * float(new_value)) + (
            (1.0 - self.alpha) * previous_state.current_ema
        )
        is_warmed_up = new_count >= self.warmup_threshold

        return EMABaselineState(
            current_ema=new_ema,
            sample_count=new_count,
            alpha=self.alpha,
            is_warmed_up=is_warmed_up,
            warmup_threshold=self.warmup_threshold,
        )

    def calculate_deviation(
        self,
        current_value: float,
        baseline_state: EMABaselineState | None,
    ) -> tuple[float | None, float | None, bool]:
        """Calculate absolute and percentage deviation from baseline.

        Returns:
            (absolute_deviation, percentage_deviation, is_confident)
            where is_confident is True ONLY if baseline exists and is warmed up (N >= 24).
        """
        if baseline_state is None or not baseline_state.is_warmed_up:
            return None, None, False

        baseline = baseline_state.current_ema
        abs_dev = current_value - baseline

        if abs(baseline) < 1e-9:
            pct_dev = 100.0 if current_value > 0 else 0.0
        else:
            pct_dev = (abs_dev / baseline) * 100.0

        return abs_dev, pct_dev, True
