"""
AegisAI — LLMOps Phase 7.6 Alerting Repository

Provides high-performance, PostgreSQL-backed atomic persistence for alerts and SLOs:
- Idempotent alert creation with atomic PostgreSQL ON CONFLICT (dedup_key)
- Deterministic deduplication key computation
- Cooldown-aware occurrence increments
- Legal lifecycle state transitions (OPEN -> ACKNOWLEDGED -> RESOLVED)
- Strict parameterized tenant-scoped queries
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.database.models import (
    LLMOpsAlertModel,
    LLMOpsAlertRuleModel,
    LLMOpsSLODefinitionModel,
    LLMOpsSLOHistoryModel,
)
from aegisai.errors import BadRequestError, NotFoundError
from aegisai.llmops.alerting.contracts import (
    AlertRecord,
    AlertRuleRecord,
    AlertSeverity,
    AlertStatus,
    AlertType,
    SLODefinitionRecord,
    SLODirection,
    SLOEvaluationRecord,
    is_legal_alert_transition,
)
from aegisai.llmops.registry.contracts import ScopeType
from aegisai.logging import get_logger

logger = get_logger(__name__)


def compute_dedup_key(
    rule_id: str,
    scope: str,
    window_id: str,
    provider: str | None = None,
    model: str | None = None,
    tenant_id: str | None = None,
) -> str:
    """Compute canonical deduplication identity string."""
    prov_str = provider.strip() if provider else "all"
    mod_str = model.strip() if model else "all"
    t_str = tenant_id.strip() if tenant_id else "global"
    return f"{rule_id}:{prov_str}:{mod_str}:{scope}:{t_str}:{window_id}"


class LLMOpsAlertRepository:
    """PostgreSQL repository for alert rules, alert instances, and SLO definitions."""

    async def upsert_alert_rule(
        self,
        session: AsyncSession,
        rule: AlertRuleRecord,
    ) -> AlertRuleRecord:
        """Create or update an alert rule definition."""
        r_id = uuid.UUID(rule.rule_id)
        t_id = uuid.UUID(rule.tenant_id) if rule.tenant_id else None

        stmt = pg_insert(LLMOpsAlertRuleModel).values(
            id=r_id,
            name=rule.name,
            description=rule.description,
            alert_type=rule.alert_type.value,
            severity=rule.severity.value,
            scope=rule.scope.value,
            tenant_id=t_id,
            provider=rule.provider,
            model=rule.model,
            metric=rule.metric,
            condition=rule.condition.value,
            threshold=rule.threshold,
            baseline_deviation_pct=rule.baseline_deviation_pct,
            cooldown_seconds=rule.cooldown_seconds,
            enabled=rule.enabled,
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=[LLMOpsAlertRuleModel.id],
            set_={
                "name": stmt.excluded.name,
                "description": stmt.excluded.description,
                "severity": stmt.excluded.severity,
                "threshold": stmt.excluded.threshold,
                "baseline_deviation_pct": stmt.excluded.baseline_deviation_pct,
                "cooldown_seconds": stmt.excluded.cooldown_seconds,
                "enabled": stmt.excluded.enabled,
                "updated_at": sa.func.now(),
            },
        )
        await session.execute(stmt)
        await session.flush()
        return rule

    async def get_alert_rule(
        self,
        session: AsyncSession,
        rule_id: str,
        tenant_id: str | None = None,
    ) -> AlertRuleRecord | None:
        """Retrieve an alert rule by ID enforcing tenant scoping."""
        stmt = sa.select(LLMOpsAlertRuleModel).where(LLMOpsAlertRuleModel.id == uuid.UUID(rule_id))
        if tenant_id:
            stmt = stmt.where(
                sa.or_(
                    LLMOpsAlertRuleModel.tenant_id == uuid.UUID(tenant_id),
                    LLMOpsAlertRuleModel.tenant_id.is_(None),
                )
            )

        res = await session.execute(stmt)
        m = res.scalar_one_or_none()
        if not m:
            return None

        from aegisai.llmops.alerting.contracts import AlertCondition

        return AlertRuleRecord(
            rule_id=str(m.id),
            name=m.name,
            description=m.description,
            alert_type=AlertType(m.alert_type),
            severity=AlertSeverity(m.severity),
            scope=ScopeType(m.scope),
            tenant_id=str(m.tenant_id) if m.tenant_id else None,
            provider=m.provider,
            model=m.model,
            metric=m.metric,
            condition=AlertCondition(m.condition),
            threshold=m.threshold,
            baseline_deviation_pct=m.baseline_deviation_pct,
            cooldown_seconds=m.cooldown_seconds,
            enabled=m.enabled,
            created_at=m.created_at,
            updated_at=m.updated_at,
        )

    async def list_alert_rules(
        self,
        session: AsyncSession,
        tenant_id: str | None = None,
        enabled_only: bool = True,
    ) -> list[AlertRuleRecord]:
        """List alert rules applicable to the given scope."""
        stmt = sa.select(LLMOpsAlertRuleModel)
        if enabled_only:
            stmt = stmt.where(LLMOpsAlertRuleModel.enabled.is_(True))

        if tenant_id:
            stmt = stmt.where(
                sa.or_(
                    LLMOpsAlertRuleModel.tenant_id == uuid.UUID(tenant_id),
                    LLMOpsAlertRuleModel.tenant_id.is_(None),
                )
            )
        else:
            stmt = stmt.where(LLMOpsAlertRuleModel.tenant_id.is_(None))

        res = await session.execute(stmt)
        models = res.scalars().all()

        from aegisai.llmops.alerting.contracts import AlertCondition

        return [
            AlertRuleRecord(
                rule_id=str(m.id),
                name=m.name,
                description=m.description,
                alert_type=AlertType(m.alert_type),
                severity=AlertSeverity(m.severity),
                scope=ScopeType(m.scope),
                tenant_id=str(m.tenant_id) if m.tenant_id else None,
                provider=m.provider,
                model=m.model,
                metric=m.metric,
                condition=AlertCondition(m.condition),
                threshold=m.threshold,
                baseline_deviation_pct=m.baseline_deviation_pct,
                cooldown_seconds=m.cooldown_seconds,
                enabled=m.enabled,
                created_at=m.created_at,
                updated_at=m.updated_at,
            )
            for m in models
        ]

    async def upsert_alert(
        self,
        session: AsyncSession,
        alert: AlertRecord,
    ) -> AlertRecord:
        """Persist or deduplicate an alert instance atomically using PostgreSQL ON CONFLICT."""
        a_id = uuid.UUID(alert.alert_id)
        r_id = uuid.UUID(alert.rule_id)
        t_id = uuid.UUID(alert.tenant_id) if alert.tenant_id else None

        stmt = pg_insert(LLMOpsAlertModel).values(
            id=a_id,
            rule_id=r_id,
            dedup_key=alert.dedup_key,
            alert_type=alert.alert_type.value,
            severity=alert.severity.value,
            scope=alert.scope.value,
            tenant_id=t_id,
            provider=alert.provider,
            model=alert.model,
            window_id=alert.window_id,
            current_value=alert.current_value,
            baseline_value=alert.baseline_value,
            threshold=alert.threshold,
            deviation=alert.deviation,
            status=alert.status.value,
            first_seen=alert.first_seen,
            last_seen=alert.last_seen,
            occurrence_count=alert.occurrence_count,
            cooldown_until=alert.cooldown_until,
            details_json=alert.details,
        )

        stmt = stmt.on_conflict_do_update(
            index_elements=[LLMOpsAlertModel.dedup_key],
            set_={
                "last_seen": stmt.excluded.last_seen,
                "occurrence_count": LLMOpsAlertModel.occurrence_count + 1,
                "current_value": stmt.excluded.current_value,
                "deviation": stmt.excluded.deviation,
                "details_json": stmt.excluded.details_json,
                "updated_at": sa.func.now(),
            },
        )

        await session.execute(stmt)
        await session.flush()

        # Retrieve the canonical persisted record
        query = sa.select(LLMOpsAlertModel).where(LLMOpsAlertModel.dedup_key == alert.dedup_key)
        res = await session.execute(query)
        saved = res.scalar_one()

        return AlertRecord(
            alert_id=str(saved.id),
            rule_id=str(saved.rule_id),
            dedup_key=saved.dedup_key,
            alert_type=AlertType(saved.alert_type),
            severity=AlertSeverity(saved.severity),
            scope=ScopeType(saved.scope),
            tenant_id=str(saved.tenant_id) if saved.tenant_id else None,
            provider=saved.provider,
            model=saved.model,
            window_id=saved.window_id,
            current_value=saved.current_value,
            baseline_value=saved.baseline_value,
            threshold=saved.threshold,
            deviation=saved.deviation,
            status=AlertStatus(saved.status),
            first_seen=saved.first_seen,
            last_seen=saved.last_seen,
            occurrence_count=saved.occurrence_count,
            cooldown_until=saved.cooldown_until,
            acknowledged_at=saved.acknowledged_at,
            acknowledged_by=saved.acknowledged_by,
            resolved_at=saved.resolved_at,
            resolved_by=saved.resolved_by,
            details=saved.details_json,
            created_at=saved.created_at,
            updated_at=saved.updated_at,
        )

    async def get_alert(
        self,
        session: AsyncSession,
        alert_id: str,
        tenant_id: str | None = None,
    ) -> AlertRecord | None:
        """Retrieve an alert instance enforcing tenant security boundary."""
        stmt = sa.select(LLMOpsAlertModel).where(LLMOpsAlertModel.id == uuid.UUID(alert_id))
        if tenant_id:
            stmt = stmt.where(LLMOpsAlertModel.tenant_id == uuid.UUID(tenant_id))

        res = await session.execute(stmt)
        saved = res.scalar_one_or_none()
        if not saved:
            return None

        return AlertRecord(
            alert_id=str(saved.id),
            rule_id=str(saved.rule_id),
            dedup_key=saved.dedup_key,
            alert_type=AlertType(saved.alert_type),
            severity=AlertSeverity(saved.severity),
            scope=ScopeType(saved.scope),
            tenant_id=str(saved.tenant_id) if saved.tenant_id else None,
            provider=saved.provider,
            model=saved.model,
            window_id=saved.window_id,
            current_value=saved.current_value,
            baseline_value=saved.baseline_value,
            threshold=saved.threshold,
            deviation=saved.deviation,
            status=AlertStatus(saved.status),
            first_seen=saved.first_seen,
            last_seen=saved.last_seen,
            occurrence_count=saved.occurrence_count,
            cooldown_until=saved.cooldown_until,
            acknowledged_at=saved.acknowledged_at,
            acknowledged_by=saved.acknowledged_by,
            resolved_at=saved.resolved_at,
            resolved_by=saved.resolved_by,
            details=saved.details_json,
            created_at=saved.created_at,
            updated_at=saved.updated_at,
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
        """List alerts with filtering and pagination."""
        stmt = sa.select(LLMOpsAlertModel)
        if tenant_id:
            stmt = stmt.where(LLMOpsAlertModel.tenant_id == uuid.UUID(tenant_id))
        else:
            stmt = stmt.where(LLMOpsAlertModel.tenant_id.is_(None))

        if status:
            stmt = stmt.where(LLMOpsAlertModel.status == status.value)
        if severity:
            stmt = stmt.where(LLMOpsAlertModel.severity == severity.value)

        stmt = stmt.order_by(LLMOpsAlertModel.created_at.desc()).limit(limit).offset(offset)
        res = await session.execute(stmt)
        models = res.scalars().all()

        return [
            AlertRecord(
                alert_id=str(m.id),
                rule_id=str(m.rule_id),
                dedup_key=m.dedup_key,
                alert_type=AlertType(m.alert_type),
                severity=AlertSeverity(m.severity),
                scope=ScopeType(m.scope),
                tenant_id=str(m.tenant_id) if m.tenant_id else None,
                provider=m.provider,
                model=m.model,
                window_id=m.window_id,
                current_value=m.current_value,
                baseline_value=m.baseline_value,
                threshold=m.threshold,
                deviation=m.deviation,
                status=AlertStatus(m.status),
                first_seen=m.first_seen,
                last_seen=m.last_seen,
                occurrence_count=m.occurrence_count,
                cooldown_until=m.cooldown_until,
                acknowledged_at=m.acknowledged_at,
                acknowledged_by=m.acknowledged_by,
                resolved_at=m.resolved_at,
                resolved_by=m.resolved_by,
                details=m.details_json,
                created_at=m.created_at,
                updated_at=m.updated_at,
            )
            for m in models
        ]

    async def transition_alert_status(
        self,
        session: AsyncSession,
        alert_id: str,
        target_status: AlertStatus,
        user_id: str,
        tenant_id: str | None = None,
    ) -> AlertRecord:
        """Perform a legal lifecycle transition on an alert instance."""
        stmt = (
            sa.select(LLMOpsAlertModel)
            .where(LLMOpsAlertModel.id == uuid.UUID(alert_id))
            .with_for_update()
        )
        if tenant_id:
            stmt = stmt.where(LLMOpsAlertModel.tenant_id == uuid.UUID(tenant_id))

        res = await session.execute(stmt)
        model = res.scalar_one_or_none()
        if not model:
            raise NotFoundError(f"Alert {alert_id} not found or unauthorized.")

        current = AlertStatus(model.status)
        if not is_legal_alert_transition(current, target_status):
            msg = f"Cannot transition alert from {current.value} to {target_status.value}."
            raise BadRequestError(msg)

        now = datetime.now(UTC)
        model.status = target_status.value
        model.updated_at = now

        if target_status == AlertStatus.ACKNOWLEDGED:
            model.acknowledged_at = now
            model.acknowledged_by = user_id
        elif target_status == AlertStatus.RESOLVED:
            model.resolved_at = now
            model.resolved_by = user_id

        await session.flush()

        return AlertRecord(
            alert_id=str(model.id),
            rule_id=str(model.rule_id),
            dedup_key=model.dedup_key,
            alert_type=AlertType(model.alert_type),
            severity=AlertSeverity(model.severity),
            scope=ScopeType(model.scope),
            tenant_id=str(model.tenant_id) if model.tenant_id else None,
            provider=model.provider,
            model=model.model,
            window_id=model.window_id,
            current_value=model.current_value,
            baseline_value=model.baseline_value,
            threshold=model.threshold,
            deviation=model.deviation,
            status=AlertStatus(model.status),
            first_seen=model.first_seen,
            last_seen=model.last_seen,
            occurrence_count=model.occurrence_count,
            cooldown_until=model.cooldown_until,
            acknowledged_at=model.acknowledged_at,
            acknowledged_by=model.acknowledged_by,
            resolved_at=model.resolved_at,
            resolved_by=model.resolved_by,
            details=model.details_json,
            created_at=model.created_at,
            updated_at=model.updated_at,
        )

    async def upsert_slo_definition(
        self,
        session: AsyncSession,
        slo: SLODefinitionRecord,
    ) -> SLODefinitionRecord:
        """Create or update an SLO specification."""
        s_id = uuid.UUID(slo.slo_id)
        t_id = uuid.UUID(slo.tenant_id) if slo.tenant_id else None

        stmt = pg_insert(LLMOpsSLODefinitionModel).values(
            id=s_id,
            name=slo.name,
            description=slo.description,
            scope=slo.scope.value,
            tenant_id=t_id,
            metric=slo.metric,
            target=slo.target,
            window=slo.window,
            measurement_direction=slo.measurement_direction.value,
            minimum_sample_count=slo.minimum_sample_count,
            enabled=slo.enabled,
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=[LLMOpsSLODefinitionModel.id],
            set_={
                "name": stmt.excluded.name,
                "description": stmt.excluded.description,
                "target": stmt.excluded.target,
                "window": stmt.excluded.window,
                "minimum_sample_count": stmt.excluded.minimum_sample_count,
                "enabled": stmt.excluded.enabled,
                "updated_at": sa.func.now(),
            },
        )
        await session.execute(stmt)
        await session.flush()
        return slo

    async def list_slo_definitions(
        self,
        session: AsyncSession,
        tenant_id: str | None = None,
        enabled_only: bool = True,
    ) -> list[SLODefinitionRecord]:
        """List active SLO specifications."""
        stmt = sa.select(LLMOpsSLODefinitionModel)
        if enabled_only:
            stmt = stmt.where(LLMOpsSLODefinitionModel.enabled.is_(True))

        if tenant_id:
            stmt = stmt.where(
                sa.or_(
                    LLMOpsSLODefinitionModel.tenant_id == uuid.UUID(tenant_id),
                    LLMOpsSLODefinitionModel.tenant_id.is_(None),
                )
            )
        else:
            stmt = stmt.where(LLMOpsSLODefinitionModel.tenant_id.is_(None))

        res = await session.execute(stmt)
        models = res.scalars().all()

        return [
            SLODefinitionRecord(
                slo_id=str(m.id),
                name=m.name,
                description=m.description,
                scope=ScopeType(m.scope),
                tenant_id=str(m.tenant_id) if m.tenant_id else None,
                metric=m.metric,
                target=m.target,
                window=m.window,
                measurement_direction=SLODirection(m.measurement_direction),
                minimum_sample_count=m.minimum_sample_count,
                enabled=m.enabled,
                created_at=m.created_at,
                updated_at=m.updated_at,
            )
            for m in models
        ]

    async def record_slo_evaluation(
        self,
        session: AsyncSession,
        eval_record: SLOEvaluationRecord,
    ) -> SLOEvaluationRecord:
        """Persist an SLO compliance and error-budget evaluation snapshot."""
        stmt = pg_insert(LLMOpsSLOHistoryModel).values(
            id=uuid.UUID(eval_record.id),
            slo_id=uuid.UUID(eval_record.slo_id),
            window_start=eval_record.window_start,
            window_end=eval_record.window_end,
            observed_value=eval_record.observed_value,
            target_value=eval_record.target_value,
            sample_count=eval_record.sample_count,
            status=eval_record.status.value,
            allowed_error=eval_record.allowed_error,
            consumed_error_budget=eval_record.consumed_error_budget,
            remaining_error_budget=eval_record.remaining_error_budget,
            is_valid_sample=eval_record.is_valid_sample,
            details_json=eval_record.details,
            created_at=eval_record.evaluated_at,
        )
        stmt = stmt.on_conflict_do_update(
            constraint="uq_slo_evaluations_window",
            set_={
                "observed_value": stmt.excluded.observed_value,
                "sample_count": stmt.excluded.sample_count,
                "status": stmt.excluded.status,
                "allowed_error": stmt.excluded.allowed_error,
                "consumed_error_budget": stmt.excluded.consumed_error_budget,
                "remaining_error_budget": stmt.excluded.remaining_error_budget,
                "is_valid_sample": stmt.excluded.is_valid_sample,
                "details_json": stmt.excluded.details_json,
            },
        )
        await session.execute(stmt)
        await session.flush()
        return eval_record
