"""
AegisAI — LLMOps Phase 7.6 Alerting & SLO Service

Orchestrates alert rule evaluation, baseline maintenance, deduplication, and SLO compliance:
- Consumes pre-aggregated rollups from llmops.rollups without raw span table scans
- Evaluates rules deterministically via AlertEvaluator
- Enforces EMA 7-day baselines and 24-hour warm-up guards
- Enforces atomic deduplication keys and cooldown tracking
- Manages legal alert lifecycle state transitions
- Strictly parameterizes all tenant data queries
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.llmops.alerting.baseline import EMABaselineCalculator
from aegisai.llmops.alerting.contracts import (
    AlertEvaluationResult,
    AlertRecord,
    AlertSeverity,
    AlertStatus,
    SLOEvaluationRecord,
)
from aegisai.llmops.alerting.evaluator import AlertEvaluator
from aegisai.llmops.alerting.repository import LLMOpsAlertRepository, compute_dedup_key
from aegisai.llmops.analytics.contracts import TimeGranularity
from aegisai.llmops.analytics.repository import LLMOpsAnalyticsRepository
from aegisai.logging import get_logger

logger = get_logger(__name__)


class LLMOpsAlertService:
    """Service coordinating alerting, baselines, and SLO error budget accounting."""

    def __init__(
        self,
        alert_repo: LLMOpsAlertRepository | None = None,
        analytics_repo: LLMOpsAnalyticsRepository | None = None,
        evaluator: AlertEvaluator | None = None,
        baseline_calculator: EMABaselineCalculator | None = None,
    ) -> None:
        self.alert_repo = alert_repo or LLMOpsAlertRepository()
        self.analytics_repo = analytics_repo or LLMOpsAnalyticsRepository()
        self.evaluator = evaluator or AlertEvaluator()
        self.baseline_calculator = baseline_calculator or EMABaselineCalculator()

    async def evaluate_window_and_alert(
        self,
        session: AsyncSession,
        window_start: datetime,
        window_end: datetime,
        tenant_id: str | None = None,
        granularity: TimeGranularity = TimeGranularity.HOUR,
    ) -> list[AlertRecord]:
        """Evaluate active rules against window rollups and persist alerts."""
        # 1. Fetch active rules
        rules = await self.alert_repo.list_alert_rules(
            session, tenant_id=tenant_id, enabled_only=True
        )
        if not rules:
            return []

        # 2. Fetch system/provider/model rollups for the window
        cost_agg = await self.analytics_repo.get_cost_summary(
            session, window_start, window_end, tenant_id, granularity
        )
        lat_agg = await self.analytics_repo.get_latency_summary(
            session, window_start, window_end, tenant_id, granularity
        )
        rel_agg = await self.analytics_repo.get_reliability_summary(
            session, window_start, window_end, tenant_id, granularity
        )
        guard_agg = await self.analytics_repo.get_guardrail_summary(
            session, window_start, window_end, tenant_id
        )

        window_id = f"{int(window_start.timestamp())}_{int(window_end.timestamp())}"
        created_or_updated_alerts: list[AlertRecord] = []

        for rule in rules:
            # Determine metric value and sample counts from rollups
            metric_val: float | None = None
            sample_count: int = rel_agg.sample_count
            is_valid_sample: bool = lat_agg.is_valid_sample

            if rule.metric == "latency_p95_ms":
                metric_val = lat_agg.p95_ms
                sample_count = lat_agg.sample_count
                is_valid_sample = lat_agg.is_valid_sample
            elif rule.metric == "latency_p50_ms":
                metric_val = lat_agg.p50_ms
                sample_count = lat_agg.sample_count
                is_valid_sample = lat_agg.is_valid_sample
            elif rule.metric == "failure_rate":
                metric_val = rel_agg.failure_rate
                sample_count = rel_agg.sample_count
                is_valid_sample = rel_agg.is_valid_sample
            elif rule.metric == "rate_limit_count" or rule.metric == "429_count":
                metric_val = float(rel_agg.provider_429_count)
                sample_count = rel_agg.sample_count
                is_valid_sample = sample_count >= 30
            elif rule.metric == "server_error_count" or rule.metric == "5xx_count":
                metric_val = float(rel_agg.provider_5xx_count)
                sample_count = rel_agg.sample_count
                is_valid_sample = sample_count >= 30
            elif rule.metric == "fallback_rate":
                metric_val = rel_agg.fallback_rate
                sample_count = rel_agg.sample_count
                is_valid_sample = rel_agg.is_valid_sample
            elif rule.metric == "known_cost_usd":
                metric_val = cost_agg.known_cost_usd
                sample_count = cost_agg.sample_count
                is_valid_sample = cost_agg.is_valid_sample
            elif rule.metric == "guardrail_block_count":
                metric_val = float(guard_agg.total_evaluations) if guard_agg else 0.0
                sample_count = guard_agg.sample_count if guard_agg else 0
                is_valid_sample = sample_count >= 30

            eval_res: AlertEvaluationResult = self.evaluator.evaluate_rule(
                rule=rule,
                metric_value=metric_val,
                sample_count=sample_count,
                is_sample_valid=is_valid_sample,
            )

            if eval_res.triggered:
                dedup_key = compute_dedup_key(
                    rule_id=rule.rule_id,
                    scope=rule.scope.value,
                    window_id=window_id,
                    provider=rule.provider,
                    model=rule.model,
                    tenant_id=tenant_id,
                )

                now = datetime.now(UTC)
                cooldown_until = now + timedelta(seconds=rule.cooldown_seconds)

                alert_rec = AlertRecord(
                    alert_id=str(uuid.uuid4()),
                    rule_id=rule.rule_id,
                    dedup_key=dedup_key,
                    alert_type=rule.alert_type,
                    severity=rule.severity,
                    scope=rule.scope,
                    tenant_id=tenant_id,
                    provider=rule.provider,
                    model=rule.model,
                    window_id=window_id,
                    current_value=metric_val if metric_val is not None else 0.0,
                    baseline_value=eval_res.baseline_value,
                    threshold=eval_res.threshold,
                    deviation=eval_res.deviation,
                    status=AlertStatus.OPEN,
                    first_seen=now,
                    last_seen=now,
                    occurrence_count=1,
                    cooldown_until=cooldown_until,
                    details={"reason": eval_res.decision_reason},
                    created_at=now,
                    updated_at=now,
                )

                saved = await self.alert_repo.upsert_alert(session, alert_rec)
                created_or_updated_alerts.append(saved)
                logger.warning(
                    "llmops_alert_triggered",
                    alert_id=saved.alert_id,
                    rule_id=rule.rule_id,
                    alert_type=rule.alert_type.value,
                    severity=rule.severity.value,
                    tenant_id=tenant_id,
                    current_value=saved.current_value,
                )

        return created_or_updated_alerts

    async def evaluate_slos(
        self,
        session: AsyncSession,
        window_start: datetime,
        window_end: datetime,
        tenant_id: str | None = None,
        granularity: TimeGranularity = TimeGranularity.HOUR,
    ) -> list[SLOEvaluationRecord]:
        """Evaluate all active SLO definitions and persist compliance snapshots."""
        slos = await self.alert_repo.list_slo_definitions(
            session, tenant_id=tenant_id, enabled_only=True
        )
        if not slos:
            return []

        rel_agg = await self.analytics_repo.get_reliability_summary(
            session, window_start, window_end, tenant_id, granularity
        )
        lat_agg = await self.analytics_repo.get_latency_summary(
            session, window_start, window_end, tenant_id, granularity
        )

        results: list[SLOEvaluationRecord] = []
        for slo in slos:
            obs_val: float | None = None
            sample_count: int = rel_agg.sample_count

            if slo.metric == "success_rate":
                obs_val = rel_agg.success_rate
                sample_count = rel_agg.sample_count
            elif slo.metric == "latency_p95_ms":
                obs_val = lat_agg.p95_ms
                sample_count = lat_agg.sample_count
            elif slo.metric == "error_rate":
                obs_val = rel_agg.failure_rate
                sample_count = rel_agg.sample_count

            eval_rec = self.evaluator.evaluate_slo(
                slo=slo,
                observed_value=obs_val,
                sample_count=sample_count,
                window_start=window_start,
                window_end=window_end,
            )
            saved = await self.alert_repo.record_slo_evaluation(session, eval_rec)
            results.append(saved)

        return results

    async def acknowledge_alert(
        self,
        session: AsyncSession,
        alert_id: str,
        user_id: str,
        tenant_id: str | None = None,
    ) -> AlertRecord:
        """Acknowledge an open alert instance."""
        return await self.alert_repo.transition_alert_status(
            session=session,
            alert_id=alert_id,
            target_status=AlertStatus.ACKNOWLEDGED,
            user_id=user_id,
            tenant_id=tenant_id,
        )

    async def resolve_alert(
        self,
        session: AsyncSession,
        alert_id: str,
        user_id: str,
        tenant_id: str | None = None,
    ) -> AlertRecord:
        """Resolve an active or acknowledged alert instance."""
        return await self.alert_repo.transition_alert_status(
            session=session,
            alert_id=alert_id,
            target_status=AlertStatus.RESOLVED,
            user_id=user_id,
            tenant_id=tenant_id,
        )

    async def list_alerts(
        self,
        session: AsyncSession,
        tenant_id: str | None = None,
        status: AlertStatus | None = None,
        severity: AlertSeverity | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[AlertRecord]:
        """List alerts filtered by tenant, status, or severity."""
        return await self.alert_repo.list_alerts(
            session=session,
            tenant_id=tenant_id,
            status=status,
            severity=severity,
            limit=limit,
            offset=offset,
        )
