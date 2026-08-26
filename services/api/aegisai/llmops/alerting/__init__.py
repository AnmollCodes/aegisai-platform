"""
AegisAI — LLMOps Phase 7.6 Alerting Package

Exposes alerting contracts, baseline calculators, pure evaluator, repository, and service.
"""

from __future__ import annotations

from aegisai.llmops.alerting.baseline import EMABaselineCalculator, EMABaselineState
from aegisai.llmops.alerting.contracts import (
    AlertCondition,
    AlertEvaluationResult,
    AlertRecord,
    AlertRuleRecord,
    AlertSeverity,
    AlertStatus,
    AlertType,
    SLODefinitionRecord,
    SLODirection,
    SLOEvaluationRecord,
    SLOStatus,
    is_legal_alert_transition,
)
from aegisai.llmops.alerting.evaluator import AlertEvaluator
from aegisai.llmops.alerting.repository import LLMOpsAlertRepository, compute_dedup_key
from aegisai.llmops.alerting.service import LLMOpsAlertService

__all__ = [
    "AlertCondition",
    "AlertEvaluationResult",
    "AlertEvaluator",
    "AlertRecord",
    "AlertRuleRecord",
    "AlertSeverity",
    "AlertStatus",
    "AlertType",
    "EMABaselineCalculator",
    "EMABaselineState",
    "LLMOpsAlertRepository",
    "LLMOpsAlertService",
    "SLODefinitionRecord",
    "SLODirection",
    "SLOEvaluationRecord",
    "SLOStatus",
    "compute_dedup_key",
    "is_legal_alert_transition",
]
