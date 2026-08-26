"""
AegisAI — LLMOps Phase 7.5 API Contracts

Defines request validation models, query filters, and typed response schemas
for all operational read endpoints:
- Time window query validation with timezone handling and window bounds
- Pagination parameters
- First-class typed analytical response models
- Zero vs Unknown vs Insufficient Data semantics
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from aegisai.llmops.analytics.contracts import TimeGranularity
from aegisai.llmops.registry.contracts import ScopeType


class LLMOpsHealthResponse(BaseModel):
    """Health and operational availability of the LLMOps subsystem."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: str = Field(default="healthy", description="Subsystem operational status")
    service: str = Field(default="llmops_analytics", description="Service identifier")
    version: str = Field(default="0.1.0", description="API version")
    timestamp: datetime = Field(..., description="Current server UTC timestamp")


class CostSummaryResponse(BaseModel):
    """Aggregated cost and token metrics response."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    period_start: datetime
    period_end: datetime
    granularity: TimeGranularity
    scope: ScopeType
    tenant_id: str | None
    sample_count: int
    known_cost_usd: float
    estimated_cost_usd: float
    actual_reconciled_cost_usd: float
    unknown_cost_count: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    currency: str = "USD"
    is_valid_sample: bool = True


class LatencySummaryResponse(BaseModel):
    """Aggregated latency percentiles and breakdown response."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    period_start: datetime
    period_end: datetime
    granularity: TimeGranularity
    scope: ScopeType
    tenant_id: str | None
    sample_count: int
    is_percentile_sample_valid: bool
    average_ms: float | None
    p50_ms: float | None
    p90_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    min_ms: float | None
    max_ms: float | None
    stage_breakdown: dict[str, float] = Field(default_factory=dict)


class ReliabilitySummaryResponse(BaseModel):
    """Aggregated execution reliability and error taxonomy response."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    period_start: datetime
    period_end: datetime
    granularity: TimeGranularity
    scope: ScopeType
    tenant_id: str | None
    sample_count: int
    success_count: int
    failure_count: int
    timeout_count: int
    rate_limit_count: int
    server_error_count: int
    auth_failure_count: int
    fallback_count: int
    tool_failure_count: int
    guardrail_block_count: int
    success_rate: float | None
    failure_rate: float | None
    timeout_rate: float | None
    fallback_rate: float | None
    is_valid_sample: bool


class ProviderSummaryItem(BaseModel):
    """Provider health item."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: str
    period_start: datetime
    period_end: datetime
    request_count: int
    success_count: int
    success_rate: float | None
    error_429_count: int
    error_5xx_count: int
    timeout_count: int
    fallback_count: int
    avg_latency_ms: float | None
    p95_latency_ms: float | None
    known_cost_usd: float
    unknown_pricing_count: int
    is_valid_sample: bool


class ProvidersResponse(BaseModel):
    """Paginated list of provider operational metrics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    items: list[ProviderSummaryItem]
    total: int
    page: int
    page_size: int


class ModelSummaryItem(BaseModel):
    """Model health item preserving requested vs actual models."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    requested_model: str
    actual_model: str | None
    provider: str
    period_start: datetime
    period_end: datetime
    request_count: int
    success_count: int
    success_rate: float | None
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    known_cost_usd: float
    unknown_pricing_count: int
    fallback_count: int
    is_valid_sample: bool


class ModelsResponse(BaseModel):
    """Paginated list of model operational metrics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    items: list[ModelSummaryItem]
    total: int
    page: int
    page_size: int


class ToolSummaryItem(BaseModel):
    """Tool operational health item."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool_name: str
    period_start: datetime
    period_end: datetime
    invocation_count: int
    success_count: int
    failure_count: int
    timeout_count: int
    authorization_denied_count: int
    guardrail_block_count: int
    avg_latency_ms: float | None
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    is_valid_sample: bool


class ToolsResponse(BaseModel):
    """Paginated list of tool execution metrics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    items: list[ToolSummaryItem]
    total: int
    page: int
    page_size: int


class RAGSummaryResponse(BaseModel):
    """RAG stage latencies and retrieval operational metrics response."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    period_start: datetime
    period_end: datetime
    sample_count: int
    embedding_latency_p50_ms: float | None
    embedding_latency_p95_ms: float | None
    vector_search_latency_p50_ms: float | None
    vector_search_latency_p95_ms: float | None
    fts_latency_p50_ms: float | None
    fts_latency_p95_ms: float | None
    rrf_latency_p50_ms: float | None
    rrf_latency_p95_ms: float | None
    reranking_latency_p50_ms: float | None
    reranking_latency_p95_ms: float | None
    retrieval_total_latency_p50_ms: float | None
    retrieval_total_latency_p95_ms: float | None
    avg_retrieved_chunks: float | None
    avg_groundedness: float | None
    avg_citation_validity: float | None
    is_valid_sample: bool


class GuardrailSummaryResponse(BaseModel):
    """Guardrail observational security metrics response."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    period_start: datetime
    period_end: datetime
    total_evaluations: int
    input_block_count: int
    retrieval_suspicious_count: int
    tool_block_count: int
    output_block_count: int
    dlp_detection_count: int
    block_rate: float | None
    sample_count: int
    is_valid_sample: bool


class CombinedSummaryResponse(BaseModel):
    """Combined operational overview response."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cost: CostSummaryResponse
    latency: LatencySummaryResponse
    reliability: ReliabilitySummaryResponse
    rag: RAGSummaryResponse | None = None
    guardrails: GuardrailSummaryResponse | None = None


# ─── Alerting & SLO API Response Models (Phase 7.6) ───────────────────────────


class AlertResponseItem(BaseModel):
    """Single alert record API representation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    alert_id: str
    rule_id: str
    dedup_key: str
    alert_type: str
    severity: str
    scope: str
    tenant_id: str | None
    provider: str | None
    model: str | None
    window_id: str
    current_value: float
    baseline_value: float | None
    threshold: float | None
    deviation: float | None
    status: str
    first_seen: datetime
    last_seen: datetime
    occurrence_count: int
    cooldown_until: datetime
    acknowledged_at: datetime | None
    acknowledged_by: str | None
    resolved_at: datetime | None
    resolved_by: str | None
    created_at: datetime
    updated_at: datetime


class AlertsListResponse(BaseModel):
    """Paginated list of alerts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    items: list[AlertResponseItem]
    total: int
    page: int
    page_size: int


class SLOEvaluationResponseItem(BaseModel):
    """Evaluated SLO status and error budget."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slo_id: str
    name: str
    metric: str
    target: float
    window: str
    measurement_direction: str
    status: str
    observed_value: float | None
    sample_count: int
    allowed_error: float | None
    consumed_error_budget: float | None
    remaining_error_budget: float | None
    is_valid_sample: bool


class SLOListResponse(BaseModel):
    """List of evaluated SLOs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    items: list[SLOEvaluationResponseItem]
    total: int


class AlertActionResponse(BaseModel):
    """Response after acknowledging or resolving an alert."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: str
    alert: AlertResponseItem
