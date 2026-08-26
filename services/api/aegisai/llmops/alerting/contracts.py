"""
AegisAI — LLMOps Phase 7.6 Alerting & SLO Contracts

Defines immutable Pydantic models for:
- SLO definitions, error budgets, measurement directions, and health statuses
- Alert rule definitions, condition operators, and severity classifications
- Alert instances, deduplication identity, cooldown tracking, and lifecycle states
- Deterministic evaluation results without database side-effects
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from aegisai.llmops.registry.contracts import ScopeType


class AlertSeverity(StrEnum):
    """Priority and severity taxonomy for operational alerts."""

    INFO = "INFO"
    WARNING = "WARNING"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class AlertStatus(StrEnum):
    """Lifecycle state machine states for alerts."""

    OPEN = "OPEN"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    RESOLVED = "RESOLVED"
    SUPPRESSED = "SUPPRESSED"


class AlertType(StrEnum):
    """Classified taxonomy of operational anomaly and alert types."""

    PROVIDER_OUTAGE = "PROVIDER_OUTAGE"
    RATE_LIMIT_SPIKE = "RATE_LIMIT_SPIKE"
    SERVER_ERROR_SPIKE = "SERVER_ERROR_SPIKE"
    LATENCY_ANOMALY = "LATENCY_ANOMALY"
    FAILURE_RATE_ANOMALY = "FAILURE_RATE_ANOMALY"
    FALLBACK_SPIKE = "FALLBACK_SPIKE"
    COST_ANOMALY = "COST_ANOMALY"
    GUARDRAIL_SPIKE = "GUARDRAIL_SPIKE"
    STALE_RUN_SPIKE = "STALE_RUN_SPIKE"
    SLO_BREACH = "SLO_BREACH"
    QUALITY_REGRESSION_SIGNAL = "QUALITY_REGRESSION_SIGNAL"


class AlertCondition(StrEnum):
    """Comparison operator for rule evaluation."""

    GT = "GT"  # Greater than threshold
    GTE = "GTE"  # Greater than or equal to threshold
    LT = "LT"  # Less than threshold
    LTE = "LTE"  # Less than or equal to threshold
    BASELINE_DEVIATION_PCT_GT = "BASELINE_DEVIATION_PCT_GT"  # Value exceeds baseline by X%


class SLODirection(StrEnum):
    """Directionality of SLO compliance."""

    HIGHER_IS_BETTER = "HIGHER_IS_BETTER"  # e.g., success_rate >= 0.999
    LOWER_IS_BETTER = "LOWER_IS_BETTER"  # e.g., latency_p95 <= 500ms, error_rate <= 0.001
    ZERO_TOLERANCE = "ZERO_TOLERANCE"  # e.g., security_violation_count == 0


class SLOStatus(StrEnum):
    """SLO evaluation compliance state."""

    HEALTHY = "HEALTHY"
    AT_RISK = "AT_RISK"
    BREACHED = "BREACHED"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    EVALUATION_ERROR = "EVALUATION_ERROR"


# Legal lifecycle state transitions
LEGAL_ALERT_TRANSITIONS: dict[AlertStatus, frozenset[AlertStatus]] = {
    AlertStatus.OPEN: frozenset(
        {AlertStatus.ACKNOWLEDGED, AlertStatus.RESOLVED, AlertStatus.SUPPRESSED}
    ),
    AlertStatus.ACKNOWLEDGED: frozenset({AlertStatus.RESOLVED, AlertStatus.SUPPRESSED}),
    AlertStatus.SUPPRESSED: frozenset({AlertStatus.OPEN, AlertStatus.RESOLVED}),
    AlertStatus.RESOLVED: frozenset(),  # Terminal state: cannot transition out
}


def is_legal_alert_transition(current: AlertStatus, target: AlertStatus) -> bool:
    """Validate if transitioning from current to target status is permitted."""
    if current == target:
        return True
    return target in LEGAL_ALERT_TRANSITIONS.get(current, frozenset())


class SLODefinitionRecord(BaseModel):
    """Immutable SLO specification contract."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slo_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str = Field(..., min_length=1, max_length=128)
    description: str = Field(default="", max_length=1000)
    scope: ScopeType = ScopeType.GLOBAL
    tenant_id: str | None = None
    metric: str = Field(..., min_length=1, max_length=64)
    target: float = Field(..., description="Target numerical objective")
    window: str = Field(default="1h", description="Evaluation window duration, e.g., 1h, 24h, 7d")
    measurement_direction: SLODirection = SLODirection.HIGHER_IS_BETTER
    minimum_sample_count: int = Field(default=30, ge=1)
    enabled: bool = True
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("tenant_id", mode="after")
    @classmethod
    def validate_tenant(cls, v: str | None, info: Any) -> str | None:
        scope = info.data.get("scope")
        if scope == ScopeType.TENANT and not v:
            msg = "tenant_id is required when scope is TENANT"
            raise ValueError(msg)
        return v


class SLOEvaluationRecord(BaseModel):
    """Evaluated SLO compliance status and error budget accounting."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    slo_id: str
    window_start: datetime
    window_end: datetime
    observed_value: float | None
    target_value: float
    sample_count: int
    status: SLOStatus
    allowed_error: float | None = None
    consumed_error_budget: float | None = None
    remaining_error_budget: float | None = None
    is_valid_sample: bool = False
    details: dict[str, Any] = Field(default_factory=dict)
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class AlertRuleRecord(BaseModel):
    """Immutable alert rule configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str = Field(..., min_length=1, max_length=128)
    description: str = Field(default="", max_length=1000)
    alert_type: AlertType
    severity: AlertSeverity = AlertSeverity.WARNING
    scope: ScopeType = ScopeType.GLOBAL
    tenant_id: str | None = None
    provider: str | None = None
    model: str | None = None
    metric: str = Field(..., min_length=1, max_length=64)
    condition: AlertCondition
    threshold: float | None = None
    baseline_deviation_pct: float | None = None
    cooldown_seconds: int = Field(default=3600, ge=60, le=604800)
    enabled: bool = True
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class AlertRecord(BaseModel):
    """Persistent operational alert instance with deduplication identity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    alert_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    rule_id: str
    dedup_key: str
    alert_type: AlertType
    severity: AlertSeverity
    scope: ScopeType
    tenant_id: str | None = None
    provider: str | None = None
    model: str | None = None
    window_id: str
    current_value: float
    baseline_value: float | None = None
    threshold: float | None = None
    deviation: float | None = None
    status: AlertStatus = AlertStatus.OPEN
    first_seen: datetime
    last_seen: datetime
    occurrence_count: int = 1
    cooldown_until: datetime
    acknowledged_at: datetime | None = None
    acknowledged_by: str | None = None
    resolved_at: datetime | None = None
    resolved_by: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class AlertEvaluationResult(BaseModel):
    """Pure evaluation output for a single rule or SLO assessment."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str
    triggered: bool
    alert_type: AlertType
    severity: AlertSeverity
    decision_reason: str
    metric_value: float | None
    baseline_value: float | None
    threshold: float | None
    deviation: float | None
    sample_count: int
    sample_validity: bool
    error_budget_consumed: float | None = None
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
