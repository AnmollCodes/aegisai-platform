"""
AegisAI — LLMOps Phase 7.4 Analytics Package

Exposes analytics domain models, aggregation worker, repository, and service layer.
"""

from __future__ import annotations

from aegisai.llmops.analytics.aggregator import RollupAggregator
from aegisai.llmops.analytics.contracts import (
    CostAggregate,
    CostCategory,
    GuardrailAggregate,
    LatencyAggregate,
    ModelHealthAggregate,
    ProviderHealthAggregate,
    RAGAggregate,
    ReliabilityAggregate,
    RollupFamily,
    RollupRecord,
    TimeGranularity,
    ToolAggregate,
)
from aegisai.llmops.analytics.repository import LLMOpsAnalyticsRepository
from aegisai.llmops.analytics.service import LLMOpsAnalyticsService

__all__ = [
    "CostAggregate",
    "CostCategory",
    "GuardrailAggregate",
    "LLMOpsAnalyticsRepository",
    "LLMOpsAnalyticsService",
    "LatencyAggregate",
    "ModelHealthAggregate",
    "ProviderHealthAggregate",
    "RAGAggregate",
    "ReliabilityAggregate",
    "RollupAggregator",
    "RollupFamily",
    "RollupRecord",
    "TimeGranularity",
    "ToolAggregate",
]
