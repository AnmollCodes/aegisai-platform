"""
AegisAI — LLMOps Phase 7.6 Pure Alert & SLO Evaluator

Evaluates metrics and rollups against Alert Rules and SLO Definitions deterministically:
- Pure evaluation without side-effects or database writes
- Strict sample size discipline (N < 30 -> INSUFFICIENT_DATA / no false triggers)
- 24-hour warm-up guard for baseline anomaly detection
- Deterministic error budget accounting for HIGHER_IS_BETTER, LOWER_IS_BETTER, and ZERO_TOLERANCE
"""

from __future__ import annotations

from datetime import UTC, datetime

from aegisai.llmops.alerting.baseline import EMABaselineState
from aegisai.llmops.alerting.contracts import (
    AlertCondition,
    AlertEvaluationResult,
    AlertRuleRecord,
    SLODefinitionRecord,
    SLODirection,
    SLOEvaluationRecord,
    SLOStatus,
)


class AlertEvaluator:
    """Deterministic evaluation engine for alert rules and service-level objectives."""

    def evaluate_rule(
        self,
        rule: AlertRuleRecord,
        metric_value: float | None,
        sample_count: int,
        is_sample_valid: bool = True,
        baseline_state: EMABaselineState | None = None,
        evaluated_at: datetime | None = None,
    ) -> AlertEvaluationResult:
        """Evaluate a single AlertRuleRecord against observed metric telemetry."""
        eval_time = evaluated_at or datetime.now(UTC)

        # 1. Check if rule is enabled
        if not rule.enabled:
            return AlertEvaluationResult(
                rule_id=rule.rule_id,
                triggered=False,
                alert_type=rule.alert_type,
                severity=rule.severity,
                decision_reason="Rule is disabled",
                metric_value=metric_value,
                baseline_value=baseline_state.current_ema if baseline_state else None,
                threshold=rule.threshold,
                deviation=None,
                sample_count=sample_count,
                sample_validity=is_sample_valid,
                evaluated_at=eval_time,
            )

        # 2. Check for missing data
        if metric_value is None or sample_count == 0:
            return AlertEvaluationResult(
                rule_id=rule.rule_id,
                triggered=False,
                alert_type=rule.alert_type,
                severity=rule.severity,
                decision_reason="No observed telemetry in evaluation window",
                metric_value=None,
                baseline_value=baseline_state.current_ema if baseline_state else None,
                threshold=rule.threshold,
                deviation=None,
                sample_count=0,
                sample_validity=False,
                evaluated_at=eval_time,
            )

        # 3. Check sample-size validity (N >= 30 discipline for percentiles and rates)
        if not is_sample_valid or sample_count < 30:
            return AlertEvaluationResult(
                rule_id=rule.rule_id,
                triggered=False,
                alert_type=rule.alert_type,
                severity=rule.severity,
                decision_reason=f"Insufficient sample size (N={sample_count} < 30)",
                metric_value=metric_value,
                baseline_value=baseline_state.current_ema if baseline_state else None,
                threshold=rule.threshold,
                deviation=None,
                sample_count=sample_count,
                sample_validity=False,
                evaluated_at=eval_time,
            )

        # 4. Handle Baseline Anomaly Condition (BASELINE_DEVIATION_PCT_GT)
        if rule.condition == AlertCondition.BASELINE_DEVIATION_PCT_GT:
            if baseline_state is None or not baseline_state.is_warmed_up:
                samples = baseline_state.sample_count if baseline_state else 0
                threshold = baseline_state.warmup_threshold if baseline_state else 24
                return AlertEvaluationResult(
                    rule_id=rule.rule_id,
                    triggered=False,
                    alert_type=rule.alert_type,
                    severity=rule.severity,
                    decision_reason=(
                        f"Baseline warm-up period not met ({samples} < {threshold} samples)"
                    ),
                    metric_value=metric_value,
                    baseline_value=baseline_state.current_ema if baseline_state else None,
                    threshold=rule.threshold,
                    deviation=None,
                    sample_count=sample_count,
                    sample_validity=False,
                    evaluated_at=eval_time,
                )

            baseline = baseline_state.current_ema
            abs_dev = metric_value - baseline
            pct_dev = ((abs_dev / baseline) * 100.0) if abs(baseline) > 1e-9 else 0.0
            target_pct = rule.baseline_deviation_pct or 0.0

            triggered = pct_dev > target_pct
            if triggered:
                reason = (
                    f"Metric {metric_value:.3f} deviates {pct_dev:.1f}% "
                    f"from baseline {baseline:.3f} (threshold: >{target_pct}%)"
                )
            else:
                reason = (
                    f"Metric deviation {pct_dev:.1f}% within allowed "
                    f"threshold {target_pct}% of baseline {baseline:.3f}"
                )

            return AlertEvaluationResult(
                rule_id=rule.rule_id,
                triggered=triggered,
                alert_type=rule.alert_type,
                severity=rule.severity,
                decision_reason=reason,
                metric_value=metric_value,
                baseline_value=baseline,
                threshold=target_pct,
                deviation=pct_dev,
                sample_count=sample_count,
                sample_validity=True,
                evaluated_at=eval_time,
            )

        # 5. Handle Standard Threshold Conditions (GT, GTE, LT, LTE)
        thresh = rule.threshold if rule.threshold is not None else 0.0
        triggered = False

        if rule.condition == AlertCondition.GT:
            triggered = metric_value > thresh
        elif rule.condition == AlertCondition.GTE:
            triggered = metric_value >= thresh
        elif rule.condition == AlertCondition.LT:
            triggered = metric_value < thresh
        elif rule.condition == AlertCondition.LTE:
            triggered = metric_value <= thresh

        if triggered:
            reason = (
                f"Observed value {metric_value:.4f} breached "
                f"threshold {rule.condition.value} {thresh:.4f}"
            )
        else:
            reason = (
                f"Observed value {metric_value:.4f} compliant "
                f"with threshold {rule.condition.value} {thresh:.4f}"
            )

        return AlertEvaluationResult(
            rule_id=rule.rule_id,
            triggered=triggered,
            alert_type=rule.alert_type,
            severity=rule.severity,
            decision_reason=reason,
            metric_value=metric_value,
            baseline_value=baseline_state.current_ema if baseline_state else None,
            threshold=thresh,
            deviation=metric_value - thresh,
            sample_count=sample_count,
            sample_validity=True,
            evaluated_at=eval_time,
        )

    def evaluate_slo(
        self,
        slo: SLODefinitionRecord,
        observed_value: float | None,
        sample_count: int,
        window_start: datetime,
        window_end: datetime,
        evaluated_at: datetime | None = None,
    ) -> SLOEvaluationRecord:
        """Evaluate an SLO specification and compute error-budget consumption."""
        eval_time = evaluated_at or datetime.now(UTC)

        # Check sample-size guard
        if sample_count < slo.minimum_sample_count or observed_value is None:
            return SLOEvaluationRecord(
                slo_id=slo.slo_id,
                window_start=window_start,
                window_end=window_end,
                observed_value=observed_value,
                target_value=slo.target,
                sample_count=sample_count,
                status=SLOStatus.INSUFFICIENT_DATA,
                allowed_error=None,
                consumed_error_budget=None,
                remaining_error_budget=None,
                is_valid_sample=False,
                details={
                    "reason": f"Sample count {sample_count} < minimum {slo.minimum_sample_count}"
                },
                evaluated_at=eval_time,
            )

        target = slo.target
        val = float(observed_value)

        # ─── 1. HIGHER_IS_BETTER (e.g. Availability target = 0.999) ───────────
        if slo.measurement_direction == SLODirection.HIGHER_IS_BETTER:
            allowed_error = max(0.0, 1.0 - target)
            actual_error = max(0.0, 1.0 - val)

            if allowed_error > 1e-9:
                consumed = actual_error / allowed_error
                remaining = max(0.0, 1.0 - consumed)
            else:
                consumed = 0.0 if val >= target else 1.0
                remaining = 1.0 if val >= target else 0.0

            if consumed > 1.0:
                status = SLOStatus.BREACHED
            elif consumed > 0.8:
                status = SLOStatus.AT_RISK
            else:
                status = SLOStatus.HEALTHY

            return SLOEvaluationRecord(
                slo_id=slo.slo_id,
                window_start=window_start,
                window_end=window_end,
                observed_value=val,
                target_value=target,
                sample_count=sample_count,
                status=status,
                allowed_error=allowed_error,
                consumed_error_budget=consumed,
                remaining_error_budget=remaining,
                is_valid_sample=True,
                details={"actual_error": actual_error},
                evaluated_at=eval_time,
            )

        # ─── 2. LOWER_IS_BETTER (e.g. Latency p95 target = 500ms, Error rate target = 0.01) ───
        if slo.measurement_direction == SLODirection.LOWER_IS_BETTER:
            allowed_error = target
            actual_error = max(0.0, val)

            if allowed_error > 1e-9:
                consumed = actual_error / allowed_error
                remaining = max(0.0, 1.0 - consumed)
            else:
                consumed = 0.0 if val <= target else 1.0
                remaining = 1.0 if val <= target else 0.0

            if consumed > 1.0:
                status = SLOStatus.BREACHED
            elif consumed > 0.8:
                status = SLOStatus.AT_RISK
            else:
                status = SLOStatus.HEALTHY

            return SLOEvaluationRecord(
                slo_id=slo.slo_id,
                window_start=window_start,
                window_end=window_end,
                observed_value=val,
                target_value=target,
                sample_count=sample_count,
                status=status,
                allowed_error=allowed_error,
                consumed_error_budget=consumed,
                remaining_error_budget=remaining,
                is_valid_sample=True,
                details={"actual_error": actual_error},
                evaluated_at=eval_time,
            )

        # ─── 3. ZERO_TOLERANCE (e.g. Security Violations = 0) ──────────────────
        if slo.measurement_direction == SLODirection.ZERO_TOLERANCE:
            is_breached = val > 0.0
            return SLOEvaluationRecord(
                slo_id=slo.slo_id,
                window_start=window_start,
                window_end=window_end,
                observed_value=val,
                target_value=0.0,
                sample_count=sample_count,
                status=SLOStatus.BREACHED if is_breached else SLOStatus.HEALTHY,
                allowed_error=0.0,
                consumed_error_budget=1.0 if is_breached else 0.0,
                remaining_error_budget=0.0 if is_breached else 1.0,
                is_valid_sample=True,
                details={"violations": int(val)},
                evaluated_at=eval_time,
            )

        return SLOEvaluationRecord(
            slo_id=slo.slo_id,
            window_start=window_start,
            window_end=window_end,
            observed_value=val,
            target_value=target,
            sample_count=sample_count,
            status=SLOStatus.EVALUATION_ERROR,
            is_valid_sample=True,
            details={"error": "Unsupported measurement direction"},
            evaluated_at=eval_time,
        )
