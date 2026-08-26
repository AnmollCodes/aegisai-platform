"""
AegisAI — LLMOps Phase 7.6 Alerting & SLO Contracts Unit Tests

Verifies:
- SLO definitions, directions, and error budget calculations
- Alert rules and typed conditions
- Alert lifecycle state machine transitions
- Sample-size discipline (N < 30 -> INSUFFICIENT_DATA)
- Deterministic deduplication key computation
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest

from aegisai.llmops.alerting.contracts import (
    AlertCondition,
    AlertRuleRecord,
    AlertSeverity,
    AlertStatus,
    AlertType,
    SLODefinitionRecord,
    SLODirection,
    SLOStatus,
    is_legal_alert_transition,
)
from aegisai.llmops.alerting.evaluator import AlertEvaluator
from aegisai.llmops.alerting.repository import compute_dedup_key


class TestAlertingContracts:
    """Unit tests for pure alerting contracts, state transitions, and evaluation rules."""

    def test_legal_and_illegal_lifecycle_transitions(self) -> None:
        """Verify legal alert state progression and rejection of illegal state changes."""
        # OPEN can go to ACKNOWLEDGED, RESOLVED, SUPPRESSED
        assert is_legal_alert_transition(AlertStatus.OPEN, AlertStatus.ACKNOWLEDGED) is True
        assert is_legal_alert_transition(AlertStatus.OPEN, AlertStatus.RESOLVED) is True
        assert is_legal_alert_transition(AlertStatus.OPEN, AlertStatus.SUPPRESSED) is True
        assert is_legal_alert_transition(AlertStatus.OPEN, AlertStatus.OPEN) is True

        # ACKNOWLEDGED can go to RESOLVED, SUPPRESSED, but not back to OPEN
        assert is_legal_alert_transition(AlertStatus.ACKNOWLEDGED, AlertStatus.RESOLVED) is True
        assert is_legal_alert_transition(AlertStatus.ACKNOWLEDGED, AlertStatus.SUPPRESSED) is True
        assert is_legal_alert_transition(AlertStatus.ACKNOWLEDGED, AlertStatus.OPEN) is False

        # RESOLVED is terminal (cannot transition out to OPEN or ACKNOWLEDGED)
        assert is_legal_alert_transition(AlertStatus.RESOLVED, AlertStatus.OPEN) is False
        assert is_legal_alert_transition(AlertStatus.RESOLVED, AlertStatus.ACKNOWLEDGED) is False
        assert is_legal_alert_transition(AlertStatus.RESOLVED, AlertStatus.SUPPRESSED) is False
        assert is_legal_alert_transition(AlertStatus.RESOLVED, AlertStatus.RESOLVED) is True

        # SUPPRESSED can be re-opened or resolved
        assert is_legal_alert_transition(AlertStatus.SUPPRESSED, AlertStatus.OPEN) is True
        assert is_legal_alert_transition(AlertStatus.SUPPRESSED, AlertStatus.RESOLVED) is True
        assert is_legal_alert_transition(AlertStatus.SUPPRESSED, AlertStatus.ACKNOWLEDGED) is False

    def test_dedup_key_computation_invariance(self) -> None:
        """Verify that deduplication keys are deterministic and dimension-sensitive."""
        rule_id = str(uuid.uuid4())
        window_id = "1700000000_1700003600"

        k1 = compute_dedup_key(rule_id, "GLOBAL", window_id, "openrouter", "gpt-4o", None)
        k2 = compute_dedup_key(rule_id, "GLOBAL", window_id, "openrouter", "gpt-4o", None)
        assert k1 == k2

        # Dimension alterations change key
        k_diff_model = compute_dedup_key(
            rule_id, "GLOBAL", window_id, "openrouter", "claude-3-5", None
        )
        assert k1 != k_diff_model

        k_diff_prov = compute_dedup_key(rule_id, "GLOBAL", window_id, "bedrock", "gpt-4o", None)
        assert k1 != k_diff_prov

        k_diff_tenant = compute_dedup_key(
            rule_id, "TENANT", window_id, "openrouter", "gpt-4o", "tenant-123"
        )
        assert k1 != k_diff_tenant

        k_diff_window = compute_dedup_key(
            rule_id, "GLOBAL", "1700003600_1700007200", "openrouter", "gpt-4o", None
        )
        assert k1 != k_diff_window

    def test_slo_evaluator_higher_is_better_error_budget(self) -> None:
        """Verify error-budget accounting for HIGHER_IS_BETTER SLOs (e.g. Success Rate >= 99.5%)."""
        evaluator = AlertEvaluator()
        now = datetime.now(UTC)
        slo = SLODefinitionRecord(
            name="API Availability",
            metric="success_rate",
            target=0.995,  # 99.5% availability -> allowed error = 0.005 (0.5%)
            measurement_direction=SLODirection.HIGHER_IS_BETTER,
            minimum_sample_count=30,
        )

        # 1. Healthy: 99.8% observed (error 0.002 out of 0.005 -> 40% consumed)
        res_healthy = evaluator.evaluate_slo(
            slo=slo,
            observed_value=0.998,
            sample_count=100,
            window_start=now - timedelta(hours=1),
            window_end=now,
        )
        assert res_healthy.status == SLOStatus.HEALTHY
        assert res_healthy.allowed_error == pytest.approx(0.005, abs=1e-5)
        assert res_healthy.consumed_error_budget == pytest.approx(0.4, abs=1e-3)
        assert res_healthy.remaining_error_budget == pytest.approx(0.6, abs=1e-3)
        assert res_healthy.is_valid_sample is True

        # 2. At Risk: 99.55% observed (error 0.0045 out of 0.005 -> 90% consumed)
        res_risk = evaluator.evaluate_slo(
            slo=slo,
            observed_value=0.9955,
            sample_count=100,
            window_start=now - timedelta(hours=1),
            window_end=now,
        )
        assert res_risk.status == SLOStatus.AT_RISK
        assert res_risk.consumed_error_budget == pytest.approx(0.9, abs=1e-3)
        assert res_risk.remaining_error_budget == pytest.approx(0.1, abs=1e-3)

        # 3. Breached: 98.0% observed (error 0.020 out of 0.005 -> 400% consumed)
        res_breach = evaluator.evaluate_slo(
            slo=slo,
            observed_value=0.980,
            sample_count=100,
            window_start=now - timedelta(hours=1),
            window_end=now,
        )
        assert res_breach.status == SLOStatus.BREACHED
        assert res_breach.consumed_error_budget == pytest.approx(4.0, abs=1e-3)
        assert res_breach.remaining_error_budget == 0.0

    def test_slo_evaluator_lower_is_better_error_budget(self) -> None:
        """Verify error-budget accounting for LOWER_IS_BETTER SLOs (e.g. p95 Latency <= 500ms)."""
        evaluator = AlertEvaluator()
        now = datetime.now(UTC)
        slo = SLODefinitionRecord(
            name="p95 Latency",
            metric="latency_p95_ms",
            target=500.0,
            measurement_direction=SLODirection.LOWER_IS_BETTER,
            minimum_sample_count=30,
        )

        # 1. Healthy: 250ms observed (50% consumed)
        res = evaluator.evaluate_slo(
            slo=slo,
            observed_value=250.0,
            sample_count=50,
            window_start=now - timedelta(hours=1),
            window_end=now,
        )
        assert res.status == SLOStatus.HEALTHY
        assert res.consumed_error_budget == pytest.approx(0.5, abs=1e-3)
        assert res.remaining_error_budget == pytest.approx(0.5, abs=1e-3)

        # 2. Breached: 600ms observed (120% consumed)
        res_breach = evaluator.evaluate_slo(
            slo=slo,
            observed_value=600.0,
            sample_count=50,
            window_start=now - timedelta(hours=1),
            window_end=now,
        )
        assert res_breach.status == SLOStatus.BREACHED
        assert res_breach.consumed_error_budget == pytest.approx(1.2, abs=1e-3)
        assert res_breach.remaining_error_budget == 0.0

    def test_slo_evaluator_zero_tolerance(self) -> None:
        """Verify zero tolerance SLO (e.g. Security Violations = 0)."""
        evaluator = AlertEvaluator()
        now = datetime.now(UTC)
        slo = SLODefinitionRecord(
            name="Security Violations",
            metric="security_violations",
            target=0.0,
            measurement_direction=SLODirection.ZERO_TOLERANCE,
            minimum_sample_count=1,
        )

        res_zero = evaluator.evaluate_slo(
            slo=slo,
            observed_value=0.0,
            sample_count=100,
            window_start=now - timedelta(hours=1),
            window_end=now,
        )
        assert res_zero.status == SLOStatus.HEALTHY

        res_violation = evaluator.evaluate_slo(
            slo=slo,
            observed_value=1.0,
            sample_count=100,
            window_start=now - timedelta(hours=1),
            window_end=now,
        )
        assert res_violation.status == SLOStatus.BREACHED

    def test_sample_size_discipline_insufficient_data(self) -> None:
        """Verify that N < minimum_sample_count results in INSUFFICIENT_DATA and no false alerts."""
        evaluator = AlertEvaluator()
        now = datetime.now(UTC)

        # SLO evaluation with N=15 (< 30)
        slo = SLODefinitionRecord(
            name="Availability",
            metric="success_rate",
            target=0.999,
            minimum_sample_count=30,
        )
        res_slo = evaluator.evaluate_slo(
            slo=slo,
            observed_value=0.50,  # Terrible rate, but N is too small!
            sample_count=15,
            window_start=now - timedelta(hours=1),
            window_end=now,
        )
        assert res_slo.status == SLOStatus.INSUFFICIENT_DATA
        assert res_slo.is_valid_sample is False
        assert res_slo.consumed_error_budget is None

        # Rule evaluation with N=15 (< 30)
        rule = AlertRuleRecord(
            name="High Failure Rate",
            alert_type=AlertType.FAILURE_RATE_ANOMALY,
            severity=AlertSeverity.HIGH,
            metric="failure_rate",
            condition=AlertCondition.GT,
            threshold=0.05,
        )
        res_rule = evaluator.evaluate_rule(
            rule=rule,
            metric_value=0.50,  # 50% failure rate, but sample invalid!
            sample_count=15,
            is_sample_valid=False,
        )
        assert res_rule.triggered is False
        assert "Insufficient sample size" in res_rule.decision_reason
        assert res_rule.sample_validity is False

    def test_alert_rule_threshold_conditions(self) -> None:
        """Verify GT, GTE, LT, LTE condition evaluations."""
        evaluator = AlertEvaluator()

        rule_gt = AlertRuleRecord(
            name="Rate Limit Spike",
            alert_type=AlertType.RATE_LIMIT_SPIKE,
            metric="rate_limit_count",
            condition=AlertCondition.GT,
            threshold=10.0,
        )
        assert evaluator.evaluate_rule(rule_gt, 10.0, 50, is_sample_valid=True).triggered is False
        assert evaluator.evaluate_rule(rule_gt, 10.1, 50, is_sample_valid=True).triggered is True

        rule_gte = AlertRuleRecord(
            name="Rate Limit Spike",
            alert_type=AlertType.RATE_LIMIT_SPIKE,
            metric="rate_limit_count",
            condition=AlertCondition.GTE,
            threshold=10.0,
        )
        assert evaluator.evaluate_rule(rule_gte, 10.0, 50, is_sample_valid=True).triggered is True
