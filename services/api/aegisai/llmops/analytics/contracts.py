"""
AegisAI — LLMOps Phase 7.4 Analytics Contracts & Domain Aggregates

Defines immutable Pydantic contracts and mathematical structures for:
- Rollup families (SYSTEM, PROVIDER, MODEL, TOOL, RAG, GUARDRAIL)
- First-class typed columns for high-efficiency SQL querying
- Cost analytics (known, unknown, estimated, reconciled, token counts)
- Latency percentiles and breakdown (with N >= 30 sample size discipline)
- Reliability metrics (success, error, 429, 5xx, timeouts, fallbacks, tool failures)
- Provider health aggregates
- Model health aggregates (preserving requested vs actual distinction)
- Tool execution aggregates
- RAG stage latency and retrieval aggregates
- Guardrail observation aggregates
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from aegisai.llmops.registry.contracts import ScopeType


class TimeGranularity(StrEnum):
    """Supported aggregation time granularities."""

    MINUTE = "MINUTE"
    HOUR = "HOUR"
    DAY = "DAY"


class CostCategory(StrEnum):
    """Cost estimation and reconciliation classifications."""

    KNOWN = "KNOWN"
    UNKNOWN = "UNKNOWN"
    ESTIMATED = "ESTIMATED"
    ACTUAL_RECONCILED = "ACTUAL_RECONCILED"


class RollupFamily(StrEnum):
    """Explicit rollup families defining distinct analytical dimensions."""

    SYSTEM = "SYSTEM"  # Global or tenant-wide system overview
    PROVIDER = "PROVIDER"  # Per-provider operational metrics
    MODEL = "MODEL"  # Per (requested_model, actual_model, provider) metrics
    TOOL = "TOOL"  # Per-tool execution metrics
    RAG = "RAG"  # Per RAG stage/operation metrics
    GUARDRAIL = "GUARDRAIL"  # Per guardrail boundary observational metrics


class RollupRecord(BaseModel):
    """Persisted multi-dimensional rollup item stored in PostgreSQL as typed columns."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rollup_id: str
    granularity: TimeGranularity
    window_start: datetime
    window_end: datetime
    rollup_family: RollupFamily
    scope_type: ScopeType = ScopeType.GLOBAL
    tenant_id: str | None = None

    # Analytical Dimensions (nullable based on family)
    provider: str | None = None
    requested_model: str | None = None
    actual_model: str | None = None
    span_type: str | None = None
    tool_name: str | None = None

    # First-class Operational Counters
    sample_count: int = 0
    success_count: int = 0
    failure_count: int = 0
    timeout_count: int = 0
    rate_limit_count: int = 0  # 429 errors
    server_error_count: int = 0  # 5xx errors
    auth_failure_count: int = 0
    fallback_count: int = 0

    # First-class Tokens & Economics
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    known_cost_usd: float = 0.0
    unknown_cost_count: int = 0
    estimated_cost_usd: float = 0.0
    actual_reconciled_cost_usd: float = 0.0

    # First-class Latency Statistics
    latency_avg_ms: float | None = None
    latency_min_ms: float | None = None
    latency_max_ms: float | None = None
    latency_p50_ms: float | None = None
    latency_p90_ms: float | None = None
    latency_p95_ms: float | None = None
    latency_p99_ms: float | None = None
    is_percentile_sample_valid: bool = False

    # Domain Specific Metrics
    guardrail_block_count: int = 0
    auth_denied_count: int = 0
    retrieved_chunks_sum: int = 0
    groundedness_sum: float = 0.0
    citation_validity_sum: float = 0.0

    # Secondary Extensible Metadata (optional)
    metrics_json: dict[str, Any] = Field(default_factory=dict)


class CostAggregate(BaseModel):
    """Aggregated financial and token consumption metrics over a time window."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    period_start: datetime
    period_end: datetime
    granularity: TimeGranularity = TimeGranularity.HOUR
    scope: ScopeType = ScopeType.GLOBAL
    tenant_id: str | None = None
    sample_count: int = 0
    known_cost_usd: float = 0.0
    unknown_cost_count: int = 0
    estimated_cost_usd: float = 0.0
    actual_reconciled_cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    is_valid_sample: bool = True


class LatencyAggregate(BaseModel):
    """Aggregated latency percentiles and breakdown metrics over a time window."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    period_start: datetime
    period_end: datetime
    granularity: TimeGranularity = TimeGranularity.HOUR
    scope: ScopeType = ScopeType.GLOBAL
    tenant_id: str | None = None
    sample_count: int = 0
    p50_ms: float | None = None
    p90_ms: float | None = None
    p95_ms: float | None = None
    p99_ms: float | None = None
    avg_ms: float | None = None
    min_ms: float | None = None
    max_ms: float | None = None
    is_valid_sample: bool = False  # Set to True only when sample_count >= 30
    stage_breakdown: dict[str, float] = Field(default_factory=dict)


class ReliabilityAggregate(BaseModel):
    """Aggregated execution reliability and error taxonomy counts over a time window."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    period_start: datetime
    period_end: datetime
    granularity: TimeGranularity = TimeGranularity.HOUR
    scope: ScopeType = ScopeType.GLOBAL
    tenant_id: str | None = None
    sample_count: int = 0
    success_count: int = 0
    failure_count: int = 0
    timeout_count: int = 0
    provider_429_count: int = 0
    provider_5xx_count: int = 0
    auth_failure_count: int = 0
    fallback_count: int = 0
    tool_failure_count: int = 0
    guardrail_block_count: int = 0
    stale_run_count: int = 0
    success_rate: float | None = None
    failure_rate: float | None = None
    timeout_rate: float | None = None
    fallback_rate: float | None = None
    is_valid_sample: bool = False  # Set to True when sample_count >= 30 for rates


class ProviderHealthAggregate(BaseModel):
    """Operational health and performance metrics per model provider."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: str
    period_start: datetime
    period_end: datetime
    granularity: TimeGranularity = TimeGranularity.HOUR
    scope: ScopeType = ScopeType.GLOBAL
    tenant_id: str | None = None
    sample_count: int = 0
    request_count: int = 0
    success_count: int = 0
    error_429_count: int = 0
    error_5xx_count: int = 0
    timeout_count: int = 0
    fallback_count: int = 0
    avg_latency_ms: float | None = None
    p95_latency_ms: float | None = None
    known_cost_usd: float = 0.0
    unknown_pricing_count: int = 0
    success_rate: float | None = None
    is_valid_sample: bool = False


class ModelHealthAggregate(BaseModel):
    """Operational performance and economics metrics per requested and actual model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    requested_model: str
    actual_model: str | None = None
    provider: str
    period_start: datetime
    period_end: datetime
    granularity: TimeGranularity = TimeGranularity.HOUR
    scope: ScopeType = ScopeType.GLOBAL
    tenant_id: str | None = None
    sample_count: int = 0
    request_count: int = 0
    success_count: int = 0
    success_rate: float | None = None
    p50_latency_ms: float | None = None
    p95_latency_ms: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    known_cost_usd: float = 0.0
    unknown_pricing_count: int = 0
    fallback_count: int = 0
    is_valid_sample: bool = False


class ToolAggregate(BaseModel):
    """Operational execution metrics for individual agent tools."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool_name: str
    period_start: datetime
    period_end: datetime
    granularity: TimeGranularity = TimeGranularity.HOUR
    scope: ScopeType = ScopeType.GLOBAL
    tenant_id: str | None = None
    sample_count: int = 0
    invocation_count: int = 0
    success_count: int = 0
    failure_count: int = 0
    timeout_count: int = 0
    guardrail_block_count: int = 0
    auth_denied_count: int = 0
    p50_latency_ms: float | None = None
    p95_latency_ms: float | None = None
    avg_latency_ms: float | None = None
    is_valid_sample: bool = False


class RAGAggregate(BaseModel):
    """Operational metrics across RAG retrieval, reranking, and search stages."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    period_start: datetime
    period_end: datetime
    granularity: TimeGranularity = TimeGranularity.HOUR
    scope: ScopeType = ScopeType.GLOBAL
    tenant_id: str | None = None
    sample_count: int = 0
    embedding_latency_p50_ms: float | None = None
    embedding_latency_p95_ms: float | None = None
    vector_search_latency_p50_ms: float | None = None
    vector_search_latency_p95_ms: float | None = None
    fts_latency_p50_ms: float | None = None
    fts_latency_p95_ms: float | None = None
    rrf_latency_p50_ms: float | None = None
    rrf_latency_p95_ms: float | None = None
    reranking_latency_p50_ms: float | None = None
    reranking_latency_p95_ms: float | None = None
    retrieval_total_latency_p50_ms: float | None = None
    retrieval_total_latency_p95_ms: float | None = None
    avg_retrieved_chunks: float | None = None
    avg_groundedness: float | None = None
    avg_citation_validity: float | None = None
    is_valid_sample: bool = False


class GuardrailAggregate(BaseModel):
    """Observational security metrics from guardrail telemetry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    period_start: datetime
    period_end: datetime
    granularity: TimeGranularity = TimeGranularity.HOUR
    scope: ScopeType = ScopeType.GLOBAL
    tenant_id: str | None = None
    total_evaluations: int = 0
    input_block_count: int = 0
    retrieval_suspicious_count: int = 0
    tool_block_count: int = 0
    output_block_count: int = 0
    dlp_detection_count: int = 0
    block_rate: float | None = None
    sample_count: int = 0
    is_valid_sample: bool = False
