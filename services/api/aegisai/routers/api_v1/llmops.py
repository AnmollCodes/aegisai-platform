"""
AegisAI — LLMOps Analytics Operational Read API Router (Phase 7.5)

Provides authenticated, tenant-isolated, high-performance read APIs:
- Strict JWT authentication and tenant authorization gating
- Time-window validation and protection against excessive query spans
- Direct querying over llmops.rollups without raw span table scans
- Strict separation between 0, unknown, and insufficient data (N < 30)
- Endpoints for health, summary, cost, latency, reliability, providers, models, tools, RAG, DLP
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.auth.dependencies import get_current_identity
from aegisai.auth.identity import AuthenticatedIdentity
from aegisai.config import Settings, get_settings
from aegisai.database.connection import get_db
from aegisai.errors import BadRequestError, ForbiddenError, NotFoundError
from aegisai.llmops.alerting.contracts import AlertSeverity, AlertStatus
from aegisai.llmops.alerting.service import LLMOpsAlertService
from aegisai.llmops.analytics.api_contracts import (
    AlertActionResponse,
    AlertResponseItem,
    AlertsListResponse,
    CombinedSummaryResponse,
    CostSummaryResponse,
    GuardrailSummaryResponse,
    LatencySummaryResponse,
    LLMOpsHealthResponse,
    ModelsResponse,
    ModelSummaryItem,
    ProvidersResponse,
    ProviderSummaryItem,
    RAGSummaryResponse,
    ReliabilitySummaryResponse,
    SLOEvaluationResponseItem,
    SLOListResponse,
    ToolsResponse,
    ToolSummaryItem,
)
from aegisai.llmops.analytics.contracts import TimeGranularity
from aegisai.llmops.analytics.service import LLMOpsAnalyticsService
from aegisai.llmops.governance.api_contracts import (
    PromotionActionResponse,
    PromotionApprovalCreate,
    PromotionListResponse,
    PromotionRequestCreate,
    PromotionResponseItem,
    RollbackListResponse,
    RollbackRequestCreate,
    RollbackResponseItem,
)
from aegisai.llmops.governance.contracts import (
    ApprovalDecision,
    ArtifactType,
    PromotionStatus,
)
from aegisai.llmops.governance.service import LLMOpsGovernanceService
from aegisai.llmops.registry.contracts import ScopeType
from aegisai.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/llmops", tags=["llmops"])

# Dependency for service layer
_analytics_service_instance: LLMOpsAnalyticsService | None = None
_alert_service_instance: LLMOpsAlertService | None = None
_governance_service_instance: LLMOpsGovernanceService | None = None


def get_analytics_service() -> LLMOpsAnalyticsService:
    """Provide singleton instance of LLMOpsAnalyticsService."""
    global _analytics_service_instance  # noqa: PLW0603
    if _analytics_service_instance is None:
        _analytics_service_instance = LLMOpsAnalyticsService()
    return _analytics_service_instance


def get_alert_service() -> LLMOpsAlertService:
    """Provide singleton instance of LLMOpsAlertService."""
    global _alert_service_instance  # noqa: PLW0603
    if _alert_service_instance is None:
        _alert_service_instance = LLMOpsAlertService()
    return _alert_service_instance


def get_governance_service() -> LLMOpsGovernanceService:
    """Provide singleton instance of LLMOpsGovernanceService."""
    global _governance_service_instance  # noqa: PLW0603
    if _governance_service_instance is None:
        _governance_service_instance = LLMOpsGovernanceService()
    return _governance_service_instance


def _validate_and_resolve_scope(
    identity: AuthenticatedIdentity,
    scope: str | None,
    tenant_id: str | None,
) -> tuple[str | None, str]:
    """Validate user roles and resolve effective tenant_id and scope type."""
    is_admin = identity.has_role("admin", "operator")

    # Regular tenant members/viewers can never query global or another tenant
    if not is_admin:
        if scope == "global":
            logger.warning(
                "llmops_auth_forbidden_global_scope",
                user_id=identity.user_id,
                tenant_id=identity.tenant_id,
            )
            raise ForbiddenError(
                "Forbidden: tenant members are not authorized to query platform-wide metrics."
            )
        if tenant_id and tenant_id.strip() != identity.tenant_id:
            logger.warning(
                "llmops_auth_forbidden_tenant_spoofing",
                user_id=identity.user_id,
                auth_tenant=identity.tenant_id,
                requested_tenant=tenant_id,
            )
            raise ForbiddenError(
                "Forbidden: cannot access operational analytics for another organization."
            )
        return identity.tenant_id, "TENANT"

    # Admin handling
    if scope == "global" or (not tenant_id and not scope):
        return None, "GLOBAL"

    target_tenant = tenant_id or identity.tenant_id
    return target_tenant, "TENANT"


def _validate_time_window(
    start_time: datetime,
    end_time: datetime,
    max_days: int,
) -> tuple[datetime, datetime]:
    """Validate time window bounds and ensure UTC normalization."""
    # Ensure UTC timezone awareness
    st = start_time if start_time.tzinfo else start_time.replace(tzinfo=UTC)
    et = end_time if end_time.tzinfo else end_time.replace(tzinfo=UTC)

    if st >= et:
        msg = f"Invalid time range: start ({st.isoformat()}) must be before end ({et.isoformat()})."
        raise BadRequestError(msg)

    delta = et - st
    if delta > timedelta(days=max_days):
        raise BadRequestError(
            f"Requested window of {delta.days} days exceeds maximum limit of {max_days} days."
        )

    return st, et


# ─── 1. Subsystem Health ──────────────────────────────────────────────────────


@router.get(
    "/health",
    response_model=LLMOpsHealthResponse,
    status_code=status.HTTP_200_OK,
    summary="LLMOps Analytics Health Check",
    description="Returns the operational status and timestamp of the LLMOps analytics subsystem.",
)
async def get_llmops_health() -> LLMOpsHealthResponse:
    """Return subsystem health status."""
    return LLMOpsHealthResponse(
        status="healthy",
        service="llmops_analytics",
        version="0.1.0",
        timestamp=datetime.now(UTC),
    )


# ─── 2. Cost Analytics ────────────────────────────────────────────────────────


@router.get(
    "/cost",
    response_model=CostSummaryResponse,
    status_code=status.HTTP_200_OK,
    summary="LLMOps Cost Analytics",
    description="Retrieves aggregated known, estimated, reconciled costs and token consumption.",
)
async def get_cost_summary(
    start_time: Annotated[datetime, Query(description="Window start (UTC)")],
    end_time: Annotated[datetime, Query(description="Window end (UTC)")],
    granularity: Annotated[
        TimeGranularity, Query(description="Aggregation granularity")
    ] = TimeGranularity.HOUR,
    scope: Annotated[str | None, Query(description="Optional scope: 'global' or 'tenant'")] = None,
    tenant_id: Annotated[
        str | None, Query(description="Optional tenant filter (admins only)")
    ] = None,
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)] = None,  # type: ignore[assignment]
    session: Annotated[AsyncSession, Depends(get_db)] = None,  # type: ignore[assignment]
    settings: Annotated[Settings, Depends(get_settings)] = None,  # type: ignore[assignment]
    service: Annotated[LLMOpsAnalyticsService, Depends(get_analytics_service)] = None,  # type: ignore[assignment]
) -> CostSummaryResponse:
    """Get aggregated cost and token consumption."""
    st, et = _validate_time_window(start_time, end_time, settings.llmops_max_query_window_days)
    eff_tenant, _ = _validate_and_resolve_scope(identity, scope, tenant_id)

    agg = await service.get_cost_summary(
        session=session,
        start_time=st,
        end_time=et,
        tenant_id=eff_tenant,
        granularity=granularity,
    )

    return CostSummaryResponse(
        period_start=agg.period_start,
        period_end=agg.period_end,
        granularity=agg.granularity,
        scope=agg.scope,
        tenant_id=agg.tenant_id,
        sample_count=agg.sample_count,
        known_cost_usd=agg.known_cost_usd,
        estimated_cost_usd=agg.estimated_cost_usd,
        actual_reconciled_cost_usd=agg.actual_reconciled_cost_usd,
        unknown_cost_count=agg.unknown_cost_count,
        prompt_tokens=agg.prompt_tokens,
        completion_tokens=agg.completion_tokens,
        total_tokens=agg.total_tokens,
        currency="USD",
        is_valid_sample=agg.is_valid_sample,
    )


# ─── 3. Latency Analytics ─────────────────────────────────────────────────────


@router.get(
    "/latency",
    response_model=LatencySummaryResponse,
    status_code=status.HTTP_200_OK,
    summary="LLMOps Latency Analytics",
    description="Retrieves latency percentiles (p50..p99) and stage breakdowns with N>=30 guards.",
)
async def get_latency_summary(
    start_time: Annotated[datetime, Query(description="Window start (UTC)")],
    end_time: Annotated[datetime, Query(description="Window end (UTC)")],
    granularity: Annotated[
        TimeGranularity, Query(description="Aggregation granularity")
    ] = TimeGranularity.HOUR,
    scope: Annotated[str | None, Query(description="Optional scope: 'global' or 'tenant'")] = None,
    tenant_id: Annotated[
        str | None, Query(description="Optional tenant filter (admins only)")
    ] = None,
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)] = None,  # type: ignore[assignment]
    session: Annotated[AsyncSession, Depends(get_db)] = None,  # type: ignore[assignment]
    settings: Annotated[Settings, Depends(get_settings)] = None,  # type: ignore[assignment]
    service: Annotated[LLMOpsAnalyticsService, Depends(get_analytics_service)] = None,  # type: ignore[assignment]
) -> LatencySummaryResponse:
    """Get aggregated latency percentiles and breakdown."""
    st, et = _validate_time_window(start_time, end_time, settings.llmops_max_query_window_days)
    eff_tenant, _ = _validate_and_resolve_scope(identity, scope, tenant_id)

    agg = await service.get_latency_summary(
        session=session,
        start_time=st,
        end_time=et,
        tenant_id=eff_tenant,
        granularity=granularity,
    )

    return LatencySummaryResponse(
        period_start=agg.period_start,
        period_end=agg.period_end,
        granularity=agg.granularity,
        scope=agg.scope,
        tenant_id=agg.tenant_id,
        sample_count=agg.sample_count,
        is_percentile_sample_valid=agg.is_valid_sample,
        average_ms=agg.avg_ms,
        p50_ms=agg.p50_ms,
        p90_ms=agg.p90_ms,
        p95_ms=agg.p95_ms,
        p99_ms=agg.p99_ms,
        min_ms=agg.min_ms,
        max_ms=agg.max_ms,
        stage_breakdown=agg.stage_breakdown,
    )


# ─── 4. Reliability Analytics ─────────────────────────────────────────────────


@router.get(
    "/reliability",
    response_model=ReliabilitySummaryResponse,
    status_code=status.HTTP_200_OK,
    summary="LLMOps Reliability Analytics",
    description="Retrieves execution success, failure, 429, 5xx, timeout, and fallback rates.",
)
async def get_reliability_summary(
    start_time: Annotated[datetime, Query(description="Window start (UTC)")],
    end_time: Annotated[datetime, Query(description="Window end (UTC)")],
    granularity: Annotated[
        TimeGranularity, Query(description="Aggregation granularity")
    ] = TimeGranularity.HOUR,
    scope: Annotated[str | None, Query(description="Optional scope: 'global' or 'tenant'")] = None,
    tenant_id: Annotated[
        str | None, Query(description="Optional tenant filter (admins only)")
    ] = None,
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)] = None,  # type: ignore[assignment]
    session: Annotated[AsyncSession, Depends(get_db)] = None,  # type: ignore[assignment]
    settings: Annotated[Settings, Depends(get_settings)] = None,  # type: ignore[assignment]
    service: Annotated[LLMOpsAnalyticsService, Depends(get_analytics_service)] = None,  # type: ignore[assignment]
) -> ReliabilitySummaryResponse:
    """Get aggregated execution reliability and error taxonomy."""
    st, et = _validate_time_window(start_time, end_time, settings.llmops_max_query_window_days)
    eff_tenant, _ = _validate_and_resolve_scope(identity, scope, tenant_id)

    agg = await service.get_reliability_summary(
        session=session,
        start_time=st,
        end_time=et,
        tenant_id=eff_tenant,
        granularity=granularity,
    )

    return ReliabilitySummaryResponse(
        period_start=agg.period_start,
        period_end=agg.period_end,
        granularity=agg.granularity,
        scope=agg.scope,
        tenant_id=agg.tenant_id,
        sample_count=agg.sample_count,
        success_count=agg.success_count,
        failure_count=agg.failure_count,
        timeout_count=agg.timeout_count,
        rate_limit_count=agg.provider_429_count,
        server_error_count=agg.provider_5xx_count,
        auth_failure_count=agg.auth_failure_count,
        fallback_count=agg.fallback_count,
        tool_failure_count=agg.tool_failure_count,
        guardrail_block_count=agg.guardrail_block_count,
        success_rate=agg.success_rate,
        failure_rate=agg.failure_rate,
        timeout_rate=agg.timeout_rate,
        fallback_rate=agg.fallback_rate,
        is_valid_sample=agg.is_valid_sample,
    )


# ─── 5. Provider Operational Health ───────────────────────────────────────────


@router.get(
    "/providers",
    response_model=ProvidersResponse,
    status_code=status.HTTP_200_OK,
    summary="LLMOps Provider Health",
    description="Retrieves per-provider operational metrics, SLA rates, and costs.",
)
async def get_providers(
    start_time: Annotated[datetime, Query(description="Window start (UTC)")],
    end_time: Annotated[datetime, Query(description="Window end (UTC)")],
    provider: Annotated[str | None, Query(description="Optional provider name filter")] = None,
    page: Annotated[int, Query(ge=1, description="Page index (1-based)")] = 1,
    page_size: Annotated[int, Query(ge=1, le=100, description="Items per page")] = 50,
    scope: Annotated[str | None, Query(description="Optional scope: 'global' or 'tenant'")] = None,
    tenant_id: Annotated[
        str | None, Query(description="Optional tenant filter (admins only)")
    ] = None,
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)] = None,  # type: ignore[assignment]
    session: Annotated[AsyncSession, Depends(get_db)] = None,  # type: ignore[assignment]
    settings: Annotated[Settings, Depends(get_settings)] = None,  # type: ignore[assignment]
    service: Annotated[LLMOpsAnalyticsService, Depends(get_analytics_service)] = None,  # type: ignore[assignment]
) -> ProvidersResponse:
    """Get provider operational health summaries."""
    st, et = _validate_time_window(start_time, end_time, settings.llmops_max_query_window_days)
    eff_tenant, _ = _validate_and_resolve_scope(identity, scope, tenant_id)

    items = await service.get_provider_health(
        session=session,
        start_time=st,
        end_time=et,
        tenant_id=eff_tenant,
        provider=provider,
    )

    total = len(items)
    start_idx = (page - 1) * page_size
    paged = items[start_idx : start_idx + page_size]

    summary_items = [
        ProviderSummaryItem(
            provider=p.provider,
            period_start=p.period_start,
            period_end=p.period_end,
            request_count=p.request_count,
            success_count=p.success_count,
            success_rate=p.success_rate,
            error_429_count=p.error_429_count,
            error_5xx_count=p.error_5xx_count,
            timeout_count=p.timeout_count,
            fallback_count=p.fallback_count,
            avg_latency_ms=p.avg_latency_ms,
            p95_latency_ms=p.p95_latency_ms,
            known_cost_usd=p.known_cost_usd,
            unknown_pricing_count=p.unknown_pricing_count,
            is_valid_sample=p.is_valid_sample,
        )
        for p in paged
    ]

    return ProvidersResponse(
        items=summary_items,
        total=total,
        page=page,
        page_size=page_size,
    )


# ─── 6. Model Operational Health ──────────────────────────────────────────────


@router.get(
    "/models",
    response_model=ModelsResponse,
    status_code=status.HTTP_200_OK,
    summary="LLMOps Model Health",
    description="Retrieves per-model health preserving requested vs actual models independently.",
)
async def get_models(
    start_time: Annotated[datetime, Query(description="Window start (UTC)")],
    end_time: Annotated[datetime, Query(description="Window end (UTC)")],
    requested_model: Annotated[
        str | None, Query(description="Optional requested model filter")
    ] = None,
    page: Annotated[int, Query(ge=1, description="Page index (1-based)")] = 1,
    page_size: Annotated[int, Query(ge=1, le=100, description="Items per page")] = 50,
    scope: Annotated[str | None, Query(description="Optional scope: 'global' or 'tenant'")] = None,
    tenant_id: Annotated[
        str | None, Query(description="Optional tenant filter (admins only)")
    ] = None,
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)] = None,  # type: ignore[assignment]
    session: Annotated[AsyncSession, Depends(get_db)] = None,  # type: ignore[assignment]
    settings: Annotated[Settings, Depends(get_settings)] = None,  # type: ignore[assignment]
    service: Annotated[LLMOpsAnalyticsService, Depends(get_analytics_service)] = None,  # type: ignore[assignment]
) -> ModelsResponse:
    """Get model operational health summaries."""
    st, et = _validate_time_window(start_time, end_time, settings.llmops_max_query_window_days)
    eff_tenant, _ = _validate_and_resolve_scope(identity, scope, tenant_id)

    items = await service.get_model_health(
        session=session,
        start_time=st,
        end_time=et,
        tenant_id=eff_tenant,
        requested_model=requested_model,
    )

    total = len(items)
    start_idx = (page - 1) * page_size
    paged = items[start_idx : start_idx + page_size]

    summary_items = [
        ModelSummaryItem(
            requested_model=m.requested_model,
            actual_model=m.actual_model,
            provider=m.provider,
            period_start=m.period_start,
            period_end=m.period_end,
            request_count=m.request_count,
            success_count=m.success_count,
            success_rate=m.success_rate,
            p50_latency_ms=m.p50_latency_ms,
            p95_latency_ms=m.p95_latency_ms,
            prompt_tokens=m.prompt_tokens,
            completion_tokens=m.completion_tokens,
            total_tokens=m.total_tokens,
            known_cost_usd=m.known_cost_usd,
            unknown_pricing_count=m.unknown_pricing_count,
            fallback_count=m.fallback_count,
            is_valid_sample=m.is_valid_sample,
        )
        for m in paged
    ]

    return ModelsResponse(
        items=summary_items,
        total=total,
        page=page,
        page_size=page_size,
    )


# ─── 7. Tool Operational Health ───────────────────────────────────────────────


@router.get(
    "/tools",
    response_model=ToolsResponse,
    status_code=status.HTTP_200_OK,
    summary="LLMOps Tool Health",
    description="Retrieves tool execution metrics, success/failure, and auth deny counts.",
)
async def get_tools(
    start_time: Annotated[datetime, Query(description="Window start (UTC)")],
    end_time: Annotated[datetime, Query(description="Window end (UTC)")],
    tool_name: Annotated[str | None, Query(description="Optional tool name filter")] = None,
    page: Annotated[int, Query(ge=1, description="Page index (1-based)")] = 1,
    page_size: Annotated[int, Query(ge=1, le=100, description="Items per page")] = 50,
    scope: Annotated[str | None, Query(description="Optional scope: 'global' or 'tenant'")] = None,
    tenant_id: Annotated[
        str | None, Query(description="Optional tenant filter (admins only)")
    ] = None,
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)] = None,  # type: ignore[assignment]
    session: Annotated[AsyncSession, Depends(get_db)] = None,  # type: ignore[assignment]
    settings: Annotated[Settings, Depends(get_settings)] = None,  # type: ignore[assignment]
    service: Annotated[LLMOpsAnalyticsService, Depends(get_analytics_service)] = None,  # type: ignore[assignment]
) -> ToolsResponse:
    """Get tool execution summaries."""
    st, et = _validate_time_window(start_time, end_time, settings.llmops_max_query_window_days)
    eff_tenant, _ = _validate_and_resolve_scope(identity, scope, tenant_id)

    items = await service.get_tool_health(
        session=session,
        start_time=st,
        end_time=et,
        tenant_id=eff_tenant,
        tool_name=tool_name,
    )

    total = len(items)
    start_idx = (page - 1) * page_size
    paged = items[start_idx : start_idx + page_size]

    summary_items = [
        ToolSummaryItem(
            tool_name=t.tool_name,
            period_start=t.period_start,
            period_end=t.period_end,
            invocation_count=t.invocation_count,
            success_count=t.success_count,
            failure_count=t.failure_count,
            timeout_count=t.timeout_count,
            authorization_denied_count=t.auth_denied_count,
            guardrail_block_count=t.guardrail_block_count,
            avg_latency_ms=t.avg_latency_ms,
            p50_latency_ms=t.p50_latency_ms,
            p95_latency_ms=t.p95_latency_ms,
            is_valid_sample=t.is_valid_sample,
        )
        for t in paged
    ]

    return ToolsResponse(
        items=summary_items,
        total=total,
        page=page,
        page_size=page_size,
    )


# ─── 8. RAG Operational Health ────────────────────────────────────────────────


@router.get(
    "/rag",
    response_model=RAGSummaryResponse,
    status_code=status.HTTP_200_OK,
    summary="LLMOps RAG Health",
    description="Retrieves operational metrics and stage latency percentiles across RAG retrieval.",
)
async def get_rag_health(
    start_time: Annotated[datetime, Query(description="Window start (UTC)")],
    end_time: Annotated[datetime, Query(description="Window end (UTC)")],
    scope: Annotated[str | None, Query(description="Optional scope: 'global' or 'tenant'")] = None,
    tenant_id: Annotated[
        str | None, Query(description="Optional tenant filter (admins only)")
    ] = None,
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)] = None,  # type: ignore[assignment]
    session: Annotated[AsyncSession, Depends(get_db)] = None,  # type: ignore[assignment]
    settings: Annotated[Settings, Depends(get_settings)] = None,  # type: ignore[assignment]
    service: Annotated[LLMOpsAnalyticsService, Depends(get_analytics_service)] = None,  # type: ignore[assignment]
) -> RAGSummaryResponse:
    """Get RAG operational retrieval and stage latency metrics."""
    st, et = _validate_time_window(start_time, end_time, settings.llmops_max_query_window_days)
    eff_tenant, _ = _validate_and_resolve_scope(identity, scope, tenant_id)

    rag = await service.get_rag_health(
        session=session,
        start_time=st,
        end_time=et,
        tenant_id=eff_tenant,
    )

    if not rag:
        return RAGSummaryResponse(
            period_start=st,
            period_end=et,
            sample_count=0,
            embedding_latency_p50_ms=None,
            embedding_latency_p95_ms=None,
            vector_search_latency_p50_ms=None,
            vector_search_latency_p95_ms=None,
            fts_latency_p50_ms=None,
            fts_latency_p95_ms=None,
            rrf_latency_p50_ms=None,
            rrf_latency_p95_ms=None,
            reranking_latency_p50_ms=None,
            reranking_latency_p95_ms=None,
            retrieval_total_latency_p50_ms=None,
            retrieval_total_latency_p95_ms=None,
            avg_retrieved_chunks=None,
            avg_groundedness=None,
            avg_citation_validity=None,
            is_valid_sample=False,
        )

    return RAGSummaryResponse(
        period_start=rag.period_start,
        period_end=rag.period_end,
        sample_count=rag.sample_count,
        embedding_latency_p50_ms=rag.embedding_latency_p50_ms,
        embedding_latency_p95_ms=rag.embedding_latency_p95_ms,
        vector_search_latency_p50_ms=rag.vector_search_latency_p50_ms,
        vector_search_latency_p95_ms=rag.vector_search_latency_p95_ms,
        fts_latency_p50_ms=rag.fts_latency_p50_ms,
        fts_latency_p95_ms=rag.fts_latency_p95_ms,
        rrf_latency_p50_ms=rag.rrf_latency_p50_ms,
        rrf_latency_p95_ms=rag.rrf_latency_p95_ms,
        reranking_latency_p50_ms=rag.reranking_latency_p50_ms,
        reranking_latency_p95_ms=rag.reranking_latency_p95_ms,
        retrieval_total_latency_p50_ms=rag.retrieval_total_latency_p50_ms,
        retrieval_total_latency_p95_ms=rag.retrieval_total_latency_p95_ms,
        avg_retrieved_chunks=rag.avg_retrieved_chunks,
        avg_groundedness=rag.avg_groundedness,
        avg_citation_validity=rag.avg_citation_validity,
        is_valid_sample=rag.is_valid_sample,
    )


# ─── 9. Guardrails Observational Health ───────────────────────────────────────


@router.get(
    "/guardrails",
    response_model=GuardrailSummaryResponse,
    status_code=status.HTTP_200_OK,
    summary="LLMOps Guardrails Telemetry",
    description="Retrieves observational security block and DLP finding counts.",
)
async def get_guardrails(
    start_time: Annotated[datetime, Query(description="Window start (UTC)")],
    end_time: Annotated[datetime, Query(description="Window end (UTC)")],
    scope: Annotated[str | None, Query(description="Optional scope: 'global' or 'tenant'")] = None,
    tenant_id: Annotated[
        str | None, Query(description="Optional tenant filter (admins only)")
    ] = None,
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)] = None,  # type: ignore[assignment]
    session: Annotated[AsyncSession, Depends(get_db)] = None,  # type: ignore[assignment]
    settings: Annotated[Settings, Depends(get_settings)] = None,  # type: ignore[assignment]
    service: Annotated[LLMOpsAnalyticsService, Depends(get_analytics_service)] = None,  # type: ignore[assignment]
) -> GuardrailSummaryResponse:
    """Get guardrail observational telemetry summary."""
    st, et = _validate_time_window(start_time, end_time, settings.llmops_max_query_window_days)
    eff_tenant, _ = _validate_and_resolve_scope(identity, scope, tenant_id)

    g = await service.get_guardrail_summary(
        session=session,
        start_time=st,
        end_time=et,
        tenant_id=eff_tenant,
    )

    if not g:
        return GuardrailSummaryResponse(
            period_start=st,
            period_end=et,
            total_evaluations=0,
            input_block_count=0,
            retrieval_suspicious_count=0,
            tool_block_count=0,
            output_block_count=0,
            dlp_detection_count=0,
            block_rate=None,
            sample_count=0,
            is_valid_sample=False,
        )

    return GuardrailSummaryResponse(
        period_start=g.period_start,
        period_end=g.period_end,
        total_evaluations=g.total_evaluations,
        input_block_count=g.input_block_count,
        retrieval_suspicious_count=g.retrieval_suspicious_count,
        tool_block_count=g.tool_block_count,
        output_block_count=g.output_block_count,
        dlp_detection_count=g.dlp_detection_count,
        block_rate=g.block_rate,
        sample_count=g.sample_count,
        is_valid_sample=g.is_valid_sample,
    )


# ─── 10. Combined Overview ────────────────────────────────────────────────────


@router.get(
    "/summary",
    response_model=CombinedSummaryResponse,
    status_code=status.HTTP_200_OK,
    summary="LLMOps Combined Overview",
    description="Consolidated summary spanning cost, latency, reliability, RAG, and guardrails.",
)
async def get_summary(
    start_time: Annotated[datetime, Query(description="Window start (UTC)")],
    end_time: Annotated[datetime, Query(description="Window end (UTC)")],
    granularity: Annotated[
        TimeGranularity, Query(description="Aggregation granularity")
    ] = TimeGranularity.HOUR,
    scope: Annotated[str | None, Query(description="Optional scope: 'global' or 'tenant'")] = None,
    tenant_id: Annotated[
        str | None, Query(description="Optional tenant filter (admins only)")
    ] = None,
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)] = None,  # type: ignore[assignment]
    session: Annotated[AsyncSession, Depends(get_db)] = None,  # type: ignore[assignment]
    settings: Annotated[Settings, Depends(get_settings)] = None,  # type: ignore[assignment]
    service: Annotated[LLMOpsAnalyticsService, Depends(get_analytics_service)] = None,  # type: ignore[assignment]
) -> CombinedSummaryResponse:
    """Get combined operational overview."""
    st, et = _validate_time_window(start_time, end_time, settings.llmops_max_query_window_days)
    eff_tenant, _ = _validate_and_resolve_scope(identity, scope, tenant_id)

    cost = await service.get_cost_summary(session, st, et, eff_tenant, granularity)
    latency = await service.get_latency_summary(session, st, et, eff_tenant, granularity)
    reliability = await service.get_reliability_summary(session, st, et, eff_tenant, granularity)
    rag = await service.get_rag_health(session, st, et, eff_tenant)
    guard = await service.get_guardrail_summary(session, st, et, eff_tenant)

    cost_res = CostSummaryResponse(
        period_start=cost.period_start,
        period_end=cost.period_end,
        granularity=cost.granularity,
        scope=cost.scope,
        tenant_id=cost.tenant_id,
        sample_count=cost.sample_count,
        known_cost_usd=cost.known_cost_usd,
        estimated_cost_usd=cost.estimated_cost_usd,
        actual_reconciled_cost_usd=cost.actual_reconciled_cost_usd,
        unknown_cost_count=cost.unknown_cost_count,
        prompt_tokens=cost.prompt_tokens,
        completion_tokens=cost.completion_tokens,
        total_tokens=cost.total_tokens,
        currency="USD",
        is_valid_sample=cost.is_valid_sample,
    )

    lat_res = LatencySummaryResponse(
        period_start=latency.period_start,
        period_end=latency.period_end,
        granularity=latency.granularity,
        scope=latency.scope,
        tenant_id=latency.tenant_id,
        sample_count=latency.sample_count,
        is_percentile_sample_valid=latency.is_valid_sample,
        average_ms=latency.avg_ms,
        p50_ms=latency.p50_ms,
        p90_ms=latency.p90_ms,
        p95_ms=latency.p95_ms,
        p99_ms=latency.p99_ms,
        min_ms=latency.min_ms,
        max_ms=latency.max_ms,
        stage_breakdown=latency.stage_breakdown,
    )

    rel_res = ReliabilitySummaryResponse(
        period_start=reliability.period_start,
        period_end=reliability.period_end,
        granularity=reliability.granularity,
        scope=reliability.scope,
        tenant_id=reliability.tenant_id,
        sample_count=reliability.sample_count,
        success_count=reliability.success_count,
        failure_count=reliability.failure_count,
        timeout_count=reliability.timeout_count,
        rate_limit_count=reliability.provider_429_count,
        server_error_count=reliability.provider_5xx_count,
        auth_failure_count=reliability.auth_failure_count,
        fallback_count=reliability.fallback_count,
        tool_failure_count=reliability.tool_failure_count,
        guardrail_block_count=reliability.guardrail_block_count,
        success_rate=reliability.success_rate,
        failure_rate=reliability.failure_rate,
        timeout_rate=reliability.timeout_rate,
        fallback_rate=reliability.fallback_rate,
        is_valid_sample=reliability.is_valid_sample,
    )

    rag_res = (
        RAGSummaryResponse(
            period_start=rag.period_start,
            period_end=rag.period_end,
            sample_count=rag.sample_count,
            embedding_latency_p50_ms=rag.embedding_latency_p50_ms,
            embedding_latency_p95_ms=rag.embedding_latency_p95_ms,
            vector_search_latency_p50_ms=rag.vector_search_latency_p50_ms,
            vector_search_latency_p95_ms=rag.vector_search_latency_p95_ms,
            fts_latency_p50_ms=rag.fts_latency_p50_ms,
            fts_latency_p95_ms=rag.fts_latency_p95_ms,
            rrf_latency_p50_ms=rag.rrf_latency_p50_ms,
            rrf_latency_p95_ms=rag.rrf_latency_p95_ms,
            reranking_latency_p50_ms=rag.reranking_latency_p50_ms,
            reranking_latency_p95_ms=rag.reranking_latency_p95_ms,
            retrieval_total_latency_p50_ms=rag.retrieval_total_latency_p50_ms,
            retrieval_total_latency_p95_ms=rag.retrieval_total_latency_p95_ms,
            avg_retrieved_chunks=rag.avg_retrieved_chunks,
            avg_groundedness=rag.avg_groundedness,
            avg_citation_validity=rag.avg_citation_validity,
            is_valid_sample=rag.is_valid_sample,
        )
        if rag
        else None
    )

    guard_res = (
        GuardrailSummaryResponse(
            period_start=guard.period_start,
            period_end=guard.period_end,
            total_evaluations=guard.total_evaluations,
            input_block_count=guard.input_block_count,
            retrieval_suspicious_count=guard.retrieval_suspicious_count,
            tool_block_count=guard.tool_block_count,
            output_block_count=guard.output_block_count,
            dlp_detection_count=guard.dlp_detection_count,
            block_rate=guard.block_rate,
            sample_count=guard.sample_count,
            is_valid_sample=guard.is_valid_sample,
        )
        if guard
        else None
    )

    return CombinedSummaryResponse(
        cost=cost_res,
        latency=lat_res,
        reliability=rel_res,
        rag=rag_res,
        guardrails=guard_res,
    )


# ─── 11. Operational Alerts List & Query ──────────────────────────────────────


@router.get(
    "/alerts",
    response_model=AlertsListResponse,
    status_code=status.HTTP_200_OK,
    summary="List Operational Alerts",
    description="Lists operational alerts with tenant scoping, status, and severity filters.",
)
async def list_alerts(
    status_filter: Annotated[
        AlertStatus | None, Query(alias="status", description="Filter by alert status")
    ] = None,
    severity_filter: Annotated[
        AlertSeverity | None, Query(alias="severity", description="Filter by severity")
    ] = None,
    page: Annotated[int, Query(ge=1, description="Page index (1-based)")] = 1,
    page_size: Annotated[int, Query(ge=1, le=100, description="Items per page")] = 50,
    scope: Annotated[str | None, Query(description="Optional scope: 'global' or 'tenant'")] = None,
    tenant_id: Annotated[
        str | None, Query(description="Optional tenant filter (admins only)")
    ] = None,
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)] = None,  # type: ignore[assignment]
    session: Annotated[AsyncSession, Depends(get_db)] = None,  # type: ignore[assignment]
    alert_service: Annotated[LLMOpsAlertService, Depends(get_alert_service)] = None,  # type: ignore[assignment]
) -> AlertsListResponse:
    """List alerts with pagination and tenant isolation."""
    eff_tenant, _ = _validate_and_resolve_scope(identity, scope, tenant_id)
    offset = (page - 1) * page_size

    alerts = await alert_service.list_alerts(
        session=session,
        tenant_id=eff_tenant,
        status=status_filter,
        severity=severity_filter,
        limit=page_size,
        offset=offset,
    )

    items = [
        AlertResponseItem(
            alert_id=a.alert_id,
            rule_id=a.rule_id,
            dedup_key=a.dedup_key,
            alert_type=a.alert_type.value,
            severity=a.severity.value,
            scope=a.scope.value,
            tenant_id=a.tenant_id,
            provider=a.provider,
            model=a.model,
            window_id=a.window_id,
            current_value=a.current_value,
            baseline_value=a.baseline_value,
            threshold=a.threshold,
            deviation=a.deviation,
            status=a.status.value,
            first_seen=a.first_seen,
            last_seen=a.last_seen,
            occurrence_count=a.occurrence_count,
            cooldown_until=a.cooldown_until,
            acknowledged_at=a.acknowledged_at,
            acknowledged_by=a.acknowledged_by,
            resolved_at=a.resolved_at,
            resolved_by=a.resolved_by,
            created_at=a.created_at,
            updated_at=a.updated_at,
        )
        for a in alerts
    ]

    return AlertsListResponse(
        items=items,
        total=len(items),
        page=page,
        page_size=page_size,
    )


# ─── 12. Single Alert Retrieval ───────────────────────────────────────────────


@router.get(
    "/alerts/{alert_id}",
    response_model=AlertResponseItem,
    status_code=status.HTTP_200_OK,
    summary="Get Alert Detail",
    description="Retrieves single alert instance enforcing tenant isolation boundary.",
)
async def get_alert(
    alert_id: str,
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)] = None,  # type: ignore[assignment]
    session: Annotated[AsyncSession, Depends(get_db)] = None,  # type: ignore[assignment]
    alert_service: Annotated[LLMOpsAlertService, Depends(get_alert_service)] = None,  # type: ignore[assignment]
) -> AlertResponseItem:
    """Get single alert instance by ID."""
    is_admin = identity.has_role("admin", "operator")
    eff_tenant = None if is_admin else identity.tenant_id

    alert = await alert_service.alert_repo.get_alert(
        session=session,
        alert_id=alert_id,
        tenant_id=eff_tenant,
    )
    if not alert:
        raise NotFoundError(f"Alert {alert_id} not found or unauthorized.")

    return AlertResponseItem(
        alert_id=alert.alert_id,
        rule_id=alert.rule_id,
        dedup_key=alert.dedup_key,
        alert_type=alert.alert_type.value,
        severity=alert.severity.value,
        scope=alert.scope.value,
        tenant_id=alert.tenant_id,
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
        acknowledged_at=alert.acknowledged_at,
        acknowledged_by=alert.acknowledged_by,
        resolved_at=alert.resolved_at,
        resolved_by=alert.resolved_by,
        created_at=alert.created_at,
        updated_at=alert.updated_at,
    )


# ─── 13. Acknowledge Alert ───────────────────────────────────────────────────


@router.post(
    "/alerts/{alert_id}/acknowledge",
    response_model=AlertActionResponse,
    status_code=status.HTTP_200_OK,
    summary="Acknowledge Alert",
    description="Transitions an open alert to ACKNOWLEDGED state.",
)
async def acknowledge_alert(
    alert_id: str,
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)] = None,  # type: ignore[assignment]
    session: Annotated[AsyncSession, Depends(get_db)] = None,  # type: ignore[assignment]
    alert_service: Annotated[LLMOpsAlertService, Depends(get_alert_service)] = None,  # type: ignore[assignment]
) -> AlertActionResponse:
    """Acknowledge alert with audit trail."""
    is_admin = identity.has_role("admin", "operator")
    eff_tenant = None if is_admin else identity.tenant_id

    updated = await alert_service.acknowledge_alert(
        session=session,
        alert_id=alert_id,
        user_id=identity.user_id,
        tenant_id=eff_tenant,
    )

    return AlertActionResponse(
        status="acknowledged",
        alert=AlertResponseItem(
            alert_id=updated.alert_id,
            rule_id=updated.rule_id,
            dedup_key=updated.dedup_key,
            alert_type=updated.alert_type.value,
            severity=updated.severity.value,
            scope=updated.scope.value,
            tenant_id=updated.tenant_id,
            provider=updated.provider,
            model=updated.model,
            window_id=updated.window_id,
            current_value=updated.current_value,
            baseline_value=updated.baseline_value,
            threshold=updated.threshold,
            deviation=updated.deviation,
            status=updated.status.value,
            first_seen=updated.first_seen,
            last_seen=updated.last_seen,
            occurrence_count=updated.occurrence_count,
            cooldown_until=updated.cooldown_until,
            acknowledged_at=updated.acknowledged_at,
            acknowledged_by=updated.acknowledged_by,
            resolved_at=updated.resolved_at,
            resolved_by=updated.resolved_by,
            created_at=updated.created_at,
            updated_at=updated.updated_at,
        ),
    )


# ─── 14. Resolve Alert ────────────────────────────────────────────────────────


@router.post(
    "/alerts/{alert_id}/resolve",
    response_model=AlertActionResponse,
    status_code=status.HTTP_200_OK,
    summary="Resolve Alert",
    description="Transitions an open or acknowledged alert to terminal RESOLVED state.",
)
async def resolve_alert(
    alert_id: str,
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)] = None,  # type: ignore[assignment]
    session: Annotated[AsyncSession, Depends(get_db)] = None,  # type: ignore[assignment]
    alert_service: Annotated[LLMOpsAlertService, Depends(get_alert_service)] = None,  # type: ignore[assignment]
) -> AlertActionResponse:
    """Resolve alert with audit trail."""
    is_admin = identity.has_role("admin", "operator")
    eff_tenant = None if is_admin else identity.tenant_id

    updated = await alert_service.resolve_alert(
        session=session,
        alert_id=alert_id,
        user_id=identity.user_id,
        tenant_id=eff_tenant,
    )

    return AlertActionResponse(
        status="resolved",
        alert=AlertResponseItem(
            alert_id=updated.alert_id,
            rule_id=updated.rule_id,
            dedup_key=updated.dedup_key,
            alert_type=updated.alert_type.value,
            severity=updated.severity.value,
            scope=updated.scope.value,
            tenant_id=updated.tenant_id,
            provider=updated.provider,
            model=updated.model,
            window_id=updated.window_id,
            current_value=updated.current_value,
            baseline_value=updated.baseline_value,
            threshold=updated.threshold,
            deviation=updated.deviation,
            status=updated.status.value,
            first_seen=updated.first_seen,
            last_seen=updated.last_seen,
            occurrence_count=updated.occurrence_count,
            cooldown_until=updated.cooldown_until,
            acknowledged_at=updated.acknowledged_at,
            acknowledged_by=updated.acknowledged_by,
            resolved_at=updated.resolved_at,
            resolved_by=updated.resolved_by,
            created_at=updated.created_at,
            updated_at=updated.updated_at,
        ),
    )


# ─── 15. SLO Compliance & Error Budgets ───────────────────────────────────────


@router.get(
    "/slos",
    response_model=SLOListResponse,
    status_code=status.HTTP_200_OK,
    summary="List SLOs and Error Budgets",
    description="Retrieves evaluated SLO compliance status and consumed error budgets.",
)
async def list_slos(
    start_time: Annotated[datetime, Query(description="Window start (UTC)")],
    end_time: Annotated[datetime, Query(description="Window end (UTC)")],
    granularity: Annotated[
        TimeGranularity, Query(description="Aggregation granularity")
    ] = TimeGranularity.HOUR,
    scope: Annotated[str | None, Query(description="Optional scope: 'global' or 'tenant'")] = None,
    tenant_id: Annotated[
        str | None, Query(description="Optional tenant filter (admins only)")
    ] = None,
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)] = None,  # type: ignore[assignment]
    session: Annotated[AsyncSession, Depends(get_db)] = None,  # type: ignore[assignment]
    settings: Annotated[Settings, Depends(get_settings)] = None,  # type: ignore[assignment]
    alert_service: Annotated[LLMOpsAlertService, Depends(get_alert_service)] = None,  # type: ignore[assignment]
) -> SLOListResponse:
    """Evaluate active SLOs across time window and return error budgets."""
    st, et = _validate_time_window(start_time, end_time, settings.llmops_max_query_window_days)
    eff_tenant, _ = _validate_and_resolve_scope(identity, scope, tenant_id)

    slo_evals = await alert_service.evaluate_slos(
        session=session,
        window_start=st,
        window_end=et,
        tenant_id=eff_tenant,
        granularity=granularity,
    )

    # Fetch SLO names for response mapping
    slo_defs = await alert_service.alert_repo.list_slo_definitions(
        session, tenant_id=eff_tenant, enabled_only=False
    )
    slo_map = {s.slo_id: s for s in slo_defs}

    items = [
        SLOEvaluationResponseItem(
            slo_id=e.slo_id,
            name=slo_map[e.slo_id].name if e.slo_id in slo_map else "Unknown SLO",
            metric=slo_map[e.slo_id].metric if e.slo_id in slo_map else "unknown",
            target=e.target_value,
            window=slo_map[e.slo_id].window if e.slo_id in slo_map else "1h",
            measurement_direction=(
                slo_map[e.slo_id].measurement_direction.value
                if e.slo_id in slo_map
                else "HIGHER_IS_BETTER"
            ),
            status=e.status.value,
            observed_value=e.observed_value,
            sample_count=e.sample_count,
            allowed_error=e.allowed_error,
            consumed_error_budget=e.consumed_error_budget,
            remaining_error_budget=e.remaining_error_budget,
            is_valid_sample=e.is_valid_sample,
        )
        for e in slo_evals
    ]

    return SLOListResponse(items=items, total=len(items))


# ─── Phase 7.7: Promotion & Rollback Governance Endpoints ─────────────────────


@router.post(
    "/promotions",
    response_model=PromotionResponseItem,
    status_code=status.HTTP_201_CREATED,
    summary="Submit a governed promotion request",
)
async def create_promotion_request(
    body: PromotionRequestCreate,
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)],
    session: Annotated[AsyncSession, Depends(get_db)],
    governance_service: Annotated[LLMOpsGovernanceService, Depends(get_governance_service)],
) -> PromotionResponseItem:
    """Submit a promotion request referencing immutable evaluation evidence and gate results."""
    # Tenant scoping resolution
    eff_tenant = body.tenant_id
    if body.scope == ScopeType.TENANT and not eff_tenant:
        eff_tenant = identity.tenant_id

    req = await governance_service.request_promotion(
        session=session,
        artifact_type=body.artifact_type,
        artifact_id=body.artifact_id,
        candidate_version=body.candidate_version,
        scope=body.scope,
        tenant_id=eff_tenant,
        evaluation_run_id=body.evaluation_run_id,
        reason=body.reason,
        identity=identity,
        idempotency_key=body.idempotency_key,
        policy_id=body.policy_id,
    )
    return PromotionResponseItem.from_record(req)


@router.get(
    "/promotions",
    response_model=PromotionListResponse,
    summary="List governed promotion requests",
)
async def list_promotions(
    artifact_type: Annotated[
        ArtifactType | None, Query(description="Filter by artifact type")
    ] = None,
    status_filter: Annotated[
        PromotionStatus | None,
        Query(alias="status", description="Filter by promotion status"),
    ] = None,
    scope: Annotated[str | None, Query(description="Optional scope: 'global' or 'tenant'")] = None,
    tenant_id: Annotated[
        str | None, Query(description="Optional tenant filter (admins only)")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)] = None,  # type: ignore[assignment]
    session: Annotated[AsyncSession, Depends(get_db)] = None,  # type: ignore[assignment]
    governance_service: Annotated[LLMOpsGovernanceService, Depends(get_governance_service)] = None,  # type: ignore[assignment]
) -> PromotionListResponse:
    """List promotion requests with parameterized tenant isolation."""
    eff_tenant, _ = _validate_and_resolve_scope(identity, scope, tenant_id)
    requests = await governance_service.governance_repo.list_promotion_requests(
        session=session,
        tenant_id=eff_tenant,
        artifact_type=artifact_type,
        status=status_filter,
        limit=limit,
        offset=offset,
    )
    items = [PromotionResponseItem.from_record(r) for r in requests]
    return PromotionListResponse(items=items, total=len(items), limit=limit, offset=offset)


@router.get(
    "/promotions/{promotion_id}",
    response_model=PromotionResponseItem,
    summary="Get single promotion request details",
)
async def get_promotion_request(
    promotion_id: str,
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)],
    session: Annotated[AsyncSession, Depends(get_db)],
    governance_service: Annotated[LLMOpsGovernanceService, Depends(get_governance_service)],
) -> PromotionResponseItem:
    """Fetch single promotion request with tenant isolation checks."""
    is_platform_admin = "admin" in identity.roles and (
        identity.tenant_id is None or identity.tenant_id == "00000000-0000-0000-0000-000000000000"
    )
    t_id = None if is_platform_admin else identity.tenant_id

    req = await governance_service.governance_repo.get_promotion_request(
        session=session,
        promotion_id=promotion_id,
        tenant_id=t_id,
    )
    if not req:
        msg = f"Promotion request '{promotion_id}' not found."
        raise NotFoundError(msg)

    return PromotionResponseItem.from_record(req)


@router.post(
    "/promotions/{promotion_id}/approve",
    response_model=PromotionActionResponse,
    summary="Approve a promotion request",
)
async def approve_promotion(
    promotion_id: str,
    body: PromotionApprovalCreate,
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)],
    session: Annotated[AsyncSession, Depends(get_db)],
    governance_service: Annotated[LLMOpsGovernanceService, Depends(get_governance_service)],
) -> PromotionActionResponse:
    """Approve promotion request and trigger atomic activation if criteria met."""
    updated = await governance_service.approve_promotion(
        session=session,
        promotion_id=promotion_id,
        identity=identity,
        decision=ApprovalDecision.APPROVED,
        reason=body.reason,
    )
    msg = (
        "Promotion activated successfully."
        if updated.status == PromotionStatus.ACTIVATED
        else "Promotion approved (waiting for additional approvals)."
    )
    return PromotionActionResponse(
        promotion_id=updated.promotion_id,
        status=updated.status.value,
        message=msg,
        promotion=PromotionResponseItem.from_record(updated),
    )


@router.post(
    "/promotions/{promotion_id}/reject",
    response_model=PromotionActionResponse,
    summary="Reject a promotion request",
)
async def reject_promotion(
    promotion_id: str,
    body: PromotionApprovalCreate,
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)],
    session: Annotated[AsyncSession, Depends(get_db)],
    governance_service: Annotated[LLMOpsGovernanceService, Depends(get_governance_service)],
) -> PromotionActionResponse:
    """Reject promotion request."""
    updated = await governance_service.approve_promotion(
        session=session,
        promotion_id=promotion_id,
        identity=identity,
        decision=ApprovalDecision.REJECTED,
        reason=body.reason,
    )
    return PromotionActionResponse(
        promotion_id=updated.promotion_id,
        status=updated.status.value,
        message="Promotion rejected.",
        promotion=PromotionResponseItem.from_record(updated),
    )


@router.post(
    "/promotions/{promotion_id}/cancel",
    response_model=PromotionActionResponse,
    summary="Cancel a promotion request",
)
async def cancel_promotion(
    promotion_id: str,
    body: PromotionApprovalCreate,
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)],
    session: Annotated[AsyncSession, Depends(get_db)],
    governance_service: Annotated[LLMOpsGovernanceService, Depends(get_governance_service)],
) -> PromotionActionResponse:
    """Cancel a pending promotion request."""
    updated = await governance_service.cancel_promotion(
        session=session,
        promotion_id=promotion_id,
        identity=identity,
        reason=body.reason,
    )
    return PromotionActionResponse(
        promotion_id=updated.promotion_id,
        status=updated.status.value,
        message="Promotion cancelled.",
        promotion=PromotionResponseItem.from_record(updated),
    )


@router.post(
    "/rollbacks",
    response_model=RollbackResponseItem,
    status_code=status.HTTP_201_CREATED,
    summary="Execute a governed version rollback",
)
async def execute_rollback(
    body: RollbackRequestCreate,
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)],
    session: Annotated[AsyncSession, Depends(get_db)],
    governance_service: Annotated[LLMOpsGovernanceService, Depends(get_governance_service)],
) -> RollbackResponseItem:
    """Execute governed rollback restoring an immutable historical version."""
    eff_tenant = body.tenant_id
    if body.scope == ScopeType.TENANT and not eff_tenant:
        eff_tenant = identity.tenant_id

    rollback = await governance_service.execute_rollback(
        session=session,
        artifact_type=body.artifact_type,
        artifact_id=body.artifact_id,
        target_version=body.target_version,
        scope=body.scope,
        tenant_id=eff_tenant,
        reason=body.reason,
        identity=identity,
    )
    return RollbackResponseItem.from_record(rollback)


@router.get(
    "/rollbacks",
    response_model=RollbackListResponse,
    summary="List rollback history",
)
async def list_rollbacks(
    artifact_type: Annotated[
        ArtifactType | None, Query(description="Filter by artifact type")
    ] = None,
    scope: Annotated[str | None, Query(description="Optional scope: 'global' or 'tenant'")] = None,
    tenant_id: Annotated[
        str | None, Query(description="Optional tenant filter (admins only)")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)] = None,  # type: ignore[assignment]
    session: Annotated[AsyncSession, Depends(get_db)] = None,  # type: ignore[assignment]
    governance_service: Annotated[LLMOpsGovernanceService, Depends(get_governance_service)] = None,  # type: ignore[assignment]
) -> RollbackListResponse:
    """List rollback history with tenant isolation."""
    eff_tenant, _ = _validate_and_resolve_scope(identity, scope, tenant_id)
    rollbacks = await governance_service.governance_repo.list_rollback_requests(
        session=session,
        tenant_id=eff_tenant,
        artifact_type=artifact_type,
        limit=limit,
        offset=offset,
    )
    items = [RollbackResponseItem.from_record(r) for r in rollbacks]
    return RollbackListResponse(items=items, total=len(items), limit=limit, offset=offset)


@router.get(
    "/rollbacks/{rollback_id}",
    response_model=RollbackResponseItem,
    summary="Get single rollback request details",
)
async def get_rollback_request(
    rollback_id: str,
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)],
    session: Annotated[AsyncSession, Depends(get_db)],
    governance_service: Annotated[LLMOpsGovernanceService, Depends(get_governance_service)],
) -> RollbackResponseItem:
    """Fetch single rollback request with tenant isolation checks."""
    is_platform_admin = "admin" in identity.roles and (
        identity.tenant_id is None or identity.tenant_id == "00000000-0000-0000-0000-000000000000"
    )
    t_id = None if is_platform_admin else identity.tenant_id

    rollback = await governance_service.governance_repo.get_rollback_request(
        session=session,
        rollback_id=rollback_id,
        tenant_id=t_id,
    )
    if not rollback:
        msg = f"Rollback request '{rollback_id}' not found."
        raise NotFoundError(msg)

    return RollbackResponseItem.from_record(rollback)
