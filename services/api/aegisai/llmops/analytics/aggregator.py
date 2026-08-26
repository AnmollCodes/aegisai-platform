"""
AegisAI — LLMOps Phase 7.4 Analytics Rollup Aggregator Engine

Computes deterministic, reproducible time-windowed aggregates from raw telemetry:
- Explicit rollup families (SYSTEM, PROVIDER, MODEL, TOOL, RAG, GUARDRAIL)
- First-class typed columns for high-efficiency querying (counts, tokens, costs, latencies)
- Strict N >= 30 sample size discipline for latency percentiles
- Preserves model identity (requested vs actual) and unknown pricing
- No unbounded Cartesian explosion
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Sequence
from datetime import datetime

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.database.models import LLMOpsEventModel, LLMOpsSpanModel
from aegisai.llmops.analytics.contracts import (
    RollupFamily,
    RollupRecord,
    TimeGranularity,
)
from aegisai.llmops.registry.contracts import ScopeType


def _calculate_percentile(sorted_vals: Sequence[float | int], pct: float) -> float | None:
    """Calculate percentile from a sorted list of values using linear interpolation."""
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(sorted_vals[int(k)])
    d0 = sorted_vals[int(f)] * (c - k)
    d1 = sorted_vals[int(c)] * (k - f)
    return float(d0 + d1)


class RollupAggregator:
    """Computes time-windowed analytical rollups from raw telemetry spans and events."""

    def __init__(self, sample_size_threshold: int = 30) -> None:
        self.sample_size_threshold = sample_size_threshold

    async def aggregate_window(
        self,
        session: AsyncSession,
        window_start: datetime,
        window_end: datetime,
        granularity: TimeGranularity = TimeGranularity.HOUR,
        tenant_id: str | None = None,
    ) -> list[RollupRecord]:
        """Compute multi-dimensional rollups for a specific time window and scope."""
        # 1. Fetch raw spans in time window [window_start, window_end)
        span_stmt = sa.select(LLMOpsSpanModel).where(
            LLMOpsSpanModel.start_time >= window_start,
            LLMOpsSpanModel.start_time < window_end,
        )
        if tenant_id:
            span_stmt = span_stmt.where(LLMOpsSpanModel.tenant_id == uuid.UUID(tenant_id))

        span_res = await session.execute(span_stmt)
        spans: list[LLMOpsSpanModel] = list(span_res.scalars().all())

        # 2. Fetch raw events in time window [window_start, window_end)
        event_stmt = sa.select(LLMOpsEventModel).where(
            LLMOpsEventModel.timestamp >= window_start,
            LLMOpsEventModel.timestamp < window_end,
        )
        if tenant_id:
            event_stmt = event_stmt.where(LLMOpsEventModel.tenant_id == uuid.UUID(tenant_id))

        event_res = await session.execute(event_stmt)
        events: list[LLMOpsEventModel] = list(event_res.scalars().all())

        scope = ScopeType.TENANT if tenant_id else ScopeType.GLOBAL
        records: list[RollupRecord] = []
        t_str = tenant_id or "global"
        ts = int(window_start.timestamp())

        # ─── 1. SYSTEM Rollup (Overall Overview) ──────────────────────────────
        records.append(
            self._build_system_rollup(
                spans, events, window_start, window_end, granularity, scope, tenant_id, ts, t_str
            )
        )

        # ─── 2. PROVIDER Rollups ──────────────────────────────────────────────
        records.extend(
            self._build_provider_rollups(
                spans, window_start, window_end, granularity, scope, tenant_id, ts, t_str
            )
        )

        # ─── 3. MODEL Rollups ─────────────────────────────────────────────────
        records.extend(
            self._build_model_rollups(
                spans, window_start, window_end, granularity, scope, tenant_id, ts, t_str
            )
        )

        # ─── 4. TOOL Rollups ──────────────────────────────────────────────────
        records.extend(
            self._build_tool_rollups(
                spans, window_start, window_end, granularity, scope, tenant_id, ts, t_str
            )
        )

        # ─── 5. RAG Rollups ───────────────────────────────────────────────────
        records.extend(
            self._build_rag_rollups(
                spans, window_start, window_end, granularity, scope, tenant_id, ts, t_str
            )
        )

        # ─── 6. GUARDRAIL Rollups ─────────────────────────────────────────────
        records.extend(
            self._build_guardrail_rollups(
                spans, events, window_start, window_end, granularity, scope, tenant_id, ts, t_str
            )
        )

        return records

    # ─── Rollup Family Builders ───────────────────────────────────────────────

    def _build_system_rollup(
        self,
        spans: list[LLMOpsSpanModel],
        events: list[LLMOpsEventModel],
        start: datetime,
        end: datetime,
        granularity: TimeGranularity,
        scope: ScopeType,
        tenant_id: str | None,
        ts: int,
        t_str: str,
    ) -> RollupRecord:
        """Build the overall system-level summary rollup."""
        n = len(spans)
        latencies = sorted(s.duration_ms for s in spans)
        is_valid_pct = n >= self.sample_size_threshold

        success_count = sum(1 for s in spans if s.status in ("ok", "success", "passed"))
        failure_count = sum(1 for s in spans if s.status in ("error", "failed", "failure"))
        timeout_count = sum(
            1
            for s in spans
            if s.error_code in ("TIMEOUT", "PROVIDER_TIMEOUT") or s.status == "timeout"
        )
        rate_limit_count = sum(
            1
            for s in spans
            if s.error_code in ("RATE_LIMIT", "PROVIDER_429", "PROVIDER_429_RATE_LIMIT")
        )
        server_error_count = sum(
            1
            for s in spans
            if s.error_code in ("SERVER_ERROR", "PROVIDER_5XX", "PROVIDER_5XX_SERVER_ERROR")
        )
        auth_failure_count = sum(
            1 for s in spans if s.error_code in ("AUTH_FAILED", "UNAUTHORIZED", "FORBIDDEN")
        )
        fallback_count = sum(1 for s in spans if s.fallback_used)

        prompt_tokens = sum(s.prompt_tokens or 0 for s in spans)
        completion_tokens = sum(s.completion_tokens or 0 for s in spans)
        total_tokens = sum(s.total_tokens or 0 for s in spans)
        known_cost_usd = sum(s.cost_usd for s in spans if s.cost_usd is not None)
        unknown_cost_count = sum(
            1 for s in spans if (s.span_type == "llm_generation" and s.cost_usd is None)
        )

        guardrail_blocks = sum(
            1
            for s in spans
            if s.span_type in ("guardrail", "input_guard", "output_guard", "context_guard")
            and s.status in ("blocked", "block", "violation")
        )

        by_type: dict[str, list[int]] = {}
        for s in spans:
            by_type.setdefault(s.span_type, []).append(s.duration_ms)
        stage_breakdown = {stype: sum(vals) / len(vals) for stype, vals in by_type.items() if vals}

        return RollupRecord(
            rollup_id=f"sys_{granularity.value}_{ts}_{t_str}",
            granularity=granularity,
            window_start=start,
            window_end=end,
            rollup_family=RollupFamily.SYSTEM,
            scope_type=scope,
            tenant_id=tenant_id,
            sample_count=n,
            success_count=success_count,
            failure_count=failure_count,
            timeout_count=timeout_count,
            rate_limit_count=rate_limit_count,
            server_error_count=server_error_count,
            auth_failure_count=auth_failure_count,
            fallback_count=fallback_count,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            known_cost_usd=known_cost_usd,
            unknown_cost_count=unknown_cost_count,
            estimated_cost_usd=known_cost_usd,
            actual_reconciled_cost_usd=known_cost_usd,
            latency_avg_ms=(sum(latencies) / n) if n > 0 else None,
            latency_min_ms=float(latencies[0]) if n > 0 else None,
            latency_max_ms=float(latencies[-1]) if n > 0 else None,
            latency_p50_ms=_calculate_percentile(latencies, 50.0) if is_valid_pct else None,
            latency_p90_ms=_calculate_percentile(latencies, 90.0) if is_valid_pct else None,
            latency_p95_ms=_calculate_percentile(latencies, 95.0) if is_valid_pct else None,
            latency_p99_ms=_calculate_percentile(latencies, 99.0) if is_valid_pct else None,
            is_percentile_sample_valid=is_valid_pct,
            guardrail_block_count=guardrail_blocks,
            metrics_json={"stage_breakdown": stage_breakdown},
        )

    def _build_provider_rollups(
        self,
        spans: list[LLMOpsSpanModel],
        start: datetime,
        end: datetime,
        granularity: TimeGranularity,
        scope: ScopeType,
        tenant_id: str | None,
        ts: int,
        t_str: str,
    ) -> list[RollupRecord]:
        """Build provider-level rollups."""
        by_provider: dict[str, list[LLMOpsSpanModel]] = {}
        for s in spans:
            if s.provider:
                by_provider.setdefault(s.provider, []).append(s)

        results: list[RollupRecord] = []
        for provider, p_spans in by_provider.items():
            n = len(p_spans)
            latencies = sorted(s.duration_ms for s in p_spans)
            is_valid_pct = n >= self.sample_size_threshold

            results.append(
                RollupRecord(
                    rollup_id=f"prov_{provider}_{granularity.value}_{ts}_{t_str}",
                    granularity=granularity,
                    window_start=start,
                    window_end=end,
                    rollup_family=RollupFamily.PROVIDER,
                    scope_type=scope,
                    tenant_id=tenant_id,
                    provider=provider,
                    sample_count=n,
                    success_count=sum(1 for s in p_spans if s.status in ("ok", "success")),
                    failure_count=sum(1 for s in p_spans if s.status in ("error", "failed")),
                    timeout_count=sum(1 for s in p_spans if "TIMEOUT" in (s.error_code or "")),
                    rate_limit_count=sum(1 for s in p_spans if "429" in (s.error_code or "")),
                    server_error_count=sum(
                        1
                        for s in p_spans
                        if "5XX" in (s.error_code or "") or "500" in (s.error_code or "")
                    ),
                    auth_failure_count=sum(
                        1 for s in p_spans if s.error_code in ("AUTH_FAILED", "UNAUTHORIZED")
                    ),
                    fallback_count=sum(1 for s in p_spans if s.fallback_used),
                    prompt_tokens=sum(s.prompt_tokens or 0 for s in p_spans),
                    completion_tokens=sum(s.completion_tokens or 0 for s in p_spans),
                    total_tokens=sum(s.total_tokens or 0 for s in p_spans),
                    known_cost_usd=sum(s.cost_usd for s in p_spans if s.cost_usd is not None),
                    unknown_cost_count=sum(1 for s in p_spans if s.cost_usd is None),
                    estimated_cost_usd=sum(s.cost_usd for s in p_spans if s.cost_usd is not None),
                    latency_avg_ms=(sum(latencies) / n) if n > 0 else None,
                    latency_min_ms=float(latencies[0]) if n > 0 else None,
                    latency_max_ms=float(latencies[-1]) if n > 0 else None,
                    latency_p50_ms=_calculate_percentile(latencies, 50.0) if is_valid_pct else None,
                    latency_p90_ms=_calculate_percentile(latencies, 90.0) if is_valid_pct else None,
                    latency_p95_ms=_calculate_percentile(latencies, 95.0) if is_valid_pct else None,
                    latency_p99_ms=_calculate_percentile(latencies, 99.0) if is_valid_pct else None,
                    is_percentile_sample_valid=is_valid_pct,
                )
            )
        return results

    def _build_model_rollups(
        self,
        spans: list[LLMOpsSpanModel],
        start: datetime,
        end: datetime,
        granularity: TimeGranularity,
        scope: ScopeType,
        tenant_id: str | None,
        ts: int,
        t_str: str,
    ) -> list[RollupRecord]:
        """Build model-level rollups preserving requested vs actual models."""
        by_model: dict[tuple[str, str | None, str], list[LLMOpsSpanModel]] = {}
        for s in spans:
            if s.requested_model:
                key = (s.requested_model, s.actual_model, s.provider or "unknown")
                by_model.setdefault(key, []).append(s)

        results: list[RollupRecord] = []
        for (req_m, act_m, prov), m_spans in by_model.items():
            n = len(m_spans)
            latencies = sorted(s.duration_ms for s in m_spans)
            is_valid_pct = n >= self.sample_size_threshold

            results.append(
                RollupRecord(
                    rollup_id=f"mod_{req_m}_{act_m or 'none'}_{granularity.value}_{ts}_{t_str}",
                    granularity=granularity,
                    window_start=start,
                    window_end=end,
                    rollup_family=RollupFamily.MODEL,
                    scope_type=scope,
                    tenant_id=tenant_id,
                    provider=prov,
                    requested_model=req_m,
                    actual_model=act_m,
                    sample_count=n,
                    success_count=sum(1 for s in m_spans if s.status in ("ok", "success")),
                    failure_count=sum(1 for s in m_spans if s.status in ("error", "failed")),
                    timeout_count=sum(1 for s in m_spans if "TIMEOUT" in (s.error_code or "")),
                    rate_limit_count=sum(1 for s in m_spans if "429" in (s.error_code or "")),
                    server_error_count=sum(
                        1
                        for s in m_spans
                        if "5XX" in (s.error_code or "") or "500" in (s.error_code or "")
                    ),
                    fallback_count=sum(1 for s in m_spans if s.fallback_used),
                    prompt_tokens=sum(s.prompt_tokens or 0 for s in m_spans),
                    completion_tokens=sum(s.completion_tokens or 0 for s in m_spans),
                    total_tokens=sum(s.total_tokens or 0 for s in m_spans),
                    known_cost_usd=sum(s.cost_usd for s in m_spans if s.cost_usd is not None),
                    unknown_cost_count=sum(1 for s in m_spans if s.cost_usd is None),
                    estimated_cost_usd=sum(s.cost_usd for s in m_spans if s.cost_usd is not None),
                    latency_avg_ms=(sum(latencies) / n) if n > 0 else None,
                    latency_min_ms=float(latencies[0]) if n > 0 else None,
                    latency_max_ms=float(latencies[-1]) if n > 0 else None,
                    latency_p50_ms=_calculate_percentile(latencies, 50.0) if is_valid_pct else None,
                    latency_p90_ms=_calculate_percentile(latencies, 90.0) if is_valid_pct else None,
                    latency_p95_ms=_calculate_percentile(latencies, 95.0) if is_valid_pct else None,
                    latency_p99_ms=_calculate_percentile(latencies, 99.0) if is_valid_pct else None,
                    is_percentile_sample_valid=is_valid_pct,
                )
            )
        return results

    def _build_tool_rollups(
        self,
        spans: list[LLMOpsSpanModel],
        start: datetime,
        end: datetime,
        granularity: TimeGranularity,
        scope: ScopeType,
        tenant_id: str | None,
        ts: int,
        t_str: str,
    ) -> list[RollupRecord]:
        """Build tool-level rollups."""
        tool_spans = [s for s in spans if s.span_type == "tool_execution"]
        by_tool: dict[str, list[LLMOpsSpanModel]] = {}
        for s in tool_spans:
            tool_name = (
                s.attributes.get("tool_name")
                or s.span_name.replace("tool:", "")
                or "unspecified_tool"
            )
            by_tool.setdefault(tool_name, []).append(s)

        results: list[RollupRecord] = []
        for tool_name, t_spans in by_tool.items():
            n = len(t_spans)
            latencies = sorted(s.duration_ms for s in t_spans)
            is_valid_pct = n >= self.sample_size_threshold

            results.append(
                RollupRecord(
                    rollup_id=f"tool_{tool_name}_{granularity.value}_{ts}_{t_str}",
                    granularity=granularity,
                    window_start=start,
                    window_end=end,
                    rollup_family=RollupFamily.TOOL,
                    scope_type=scope,
                    tenant_id=tenant_id,
                    tool_name=tool_name,
                    sample_count=n,
                    success_count=sum(1 for s in t_spans if s.status in ("ok", "success")),
                    failure_count=sum(1 for s in t_spans if s.status in ("error", "failed")),
                    timeout_count=sum(1 for s in t_spans if "TIMEOUT" in (s.error_code or "")),
                    auth_denied_count=sum(
                        1 for s in t_spans if s.error_code in ("AUTH_DENIED", "UNAUTHORIZED")
                    ),
                    guardrail_block_count=sum(
                        1 for s in t_spans if s.attributes.get("guardrail_blocked", False)
                    ),
                    latency_avg_ms=(sum(latencies) / n) if n > 0 else None,
                    latency_min_ms=float(latencies[0]) if n > 0 else None,
                    latency_max_ms=float(latencies[-1]) if n > 0 else None,
                    latency_p50_ms=_calculate_percentile(latencies, 50.0) if is_valid_pct else None,
                    latency_p90_ms=_calculate_percentile(latencies, 90.0) if is_valid_pct else None,
                    latency_p95_ms=_calculate_percentile(latencies, 95.0) if is_valid_pct else None,
                    latency_p99_ms=_calculate_percentile(latencies, 99.0) if is_valid_pct else None,
                    is_percentile_sample_valid=is_valid_pct,
                )
            )
        return results

    def _build_rag_rollups(
        self,
        spans: list[LLMOpsSpanModel],
        start: datetime,
        end: datetime,
        granularity: TimeGranularity,
        scope: ScopeType,
        tenant_id: str | None,
        ts: int,
        t_str: str,
    ) -> list[RollupRecord]:
        """Build RAG-level rollups for distinct RAG stages."""
        rag_types = ("embedding", "vector_search", "fts", "rrf", "reranking", "retrieval")
        by_rag: dict[str, list[LLMOpsSpanModel]] = {}
        for s in spans:
            if s.span_type in rag_types or s.span_type == "rag_retrieval":
                stype = "retrieval" if s.span_type == "rag_retrieval" else s.span_type
                by_rag.setdefault(stype, []).append(s)

        results: list[RollupRecord] = []
        for stype, r_spans in by_rag.items():
            n = len(r_spans)
            latencies = sorted(s.duration_ms for s in r_spans)
            is_valid_pct = n >= self.sample_size_threshold

            chunks_sum = sum(int(s.attributes.get("chunks_retrieved") or 0) for s in r_spans)
            groundedness_sum = sum(float(s.attributes.get("groundedness") or 0.0) for s in r_spans)
            citation_sum = sum(float(s.attributes.get("citation_validity") or 0.0) for s in r_spans)

            results.append(
                RollupRecord(
                    rollup_id=f"rag_{stype}_{granularity.value}_{ts}_{t_str}",
                    granularity=granularity,
                    window_start=start,
                    window_end=end,
                    rollup_family=RollupFamily.RAG,
                    scope_type=scope,
                    tenant_id=tenant_id,
                    span_type=stype,
                    sample_count=n,
                    success_count=sum(1 for s in r_spans if s.status in ("ok", "success")),
                    failure_count=sum(1 for s in r_spans if s.status in ("error", "failed")),
                    retrieved_chunks_sum=chunks_sum,
                    groundedness_sum=groundedness_sum,
                    citation_validity_sum=citation_sum,
                    latency_avg_ms=(sum(latencies) / n) if n > 0 else None,
                    latency_min_ms=float(latencies[0]) if n > 0 else None,
                    latency_max_ms=float(latencies[-1]) if n > 0 else None,
                    latency_p50_ms=_calculate_percentile(latencies, 50.0) if is_valid_pct else None,
                    latency_p90_ms=_calculate_percentile(latencies, 90.0) if is_valid_pct else None,
                    latency_p95_ms=_calculate_percentile(latencies, 95.0) if is_valid_pct else None,
                    latency_p99_ms=_calculate_percentile(latencies, 99.0) if is_valid_pct else None,
                    is_percentile_sample_valid=is_valid_pct,
                )
            )
        return results

    def _build_guardrail_rollups(
        self,
        spans: list[LLMOpsSpanModel],
        events: list[LLMOpsEventModel],
        start: datetime,
        end: datetime,
        granularity: TimeGranularity,
        scope: ScopeType,
        tenant_id: str | None,
        ts: int,
        t_str: str,
    ) -> list[RollupRecord]:
        """Build guardrail-level rollups across boundaries."""
        guard_types = (
            "guardrail",
            "input_guard",
            "retrieval_guard",
            "tool_guard",
            "output_guard",
            "context_guard",
            "dlp_redaction",
        )
        by_guard: dict[str, list[LLMOpsSpanModel]] = {}
        for s in spans:
            if s.span_type in guard_types:
                by_guard.setdefault(s.span_type, []).append(s)

        results: list[RollupRecord] = []
        for stype, g_spans in by_guard.items():
            n = len(g_spans)
            latencies = sorted(s.duration_ms for s in g_spans)
            is_valid_pct = n >= self.sample_size_threshold

            blocks = sum(
                1
                for s in g_spans
                if s.status in ("blocked", "block", "violation")
                or s.attributes.get("blocked", False)
            )

            results.append(
                RollupRecord(
                    rollup_id=f"guard_{stype}_{granularity.value}_{ts}_{t_str}",
                    granularity=granularity,
                    window_start=start,
                    window_end=end,
                    rollup_family=RollupFamily.GUARDRAIL,
                    scope_type=scope,
                    tenant_id=tenant_id,
                    span_type=stype,
                    sample_count=n,
                    success_count=sum(1 for s in g_spans if s.status in ("ok", "success")),
                    failure_count=sum(1 for s in g_spans if s.status in ("error", "failed")),
                    guardrail_block_count=blocks,
                    latency_avg_ms=(sum(latencies) / n) if n > 0 else None,
                    latency_min_ms=float(latencies[0]) if n > 0 else None,
                    latency_max_ms=float(latencies[-1]) if n > 0 else None,
                    latency_p50_ms=_calculate_percentile(latencies, 50.0) if is_valid_pct else None,
                    latency_p90_ms=_calculate_percentile(latencies, 90.0) if is_valid_pct else None,
                    latency_p95_ms=_calculate_percentile(latencies, 95.0) if is_valid_pct else None,
                    latency_p99_ms=_calculate_percentile(latencies, 99.0) if is_valid_pct else None,
                    is_percentile_sample_valid=is_valid_pct,
                )
            )
        return results
