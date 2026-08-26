"""
AegisAI — LLMOps Phase 7.4 Analytics Repository

Provides data access and persistence abstraction for time-windowed analytical rollups:
- Idempotent upsert of RollupRecord items into PostgreSQL (ON CONFLICT DO UPDATE)
- First-class typed column reads for high-performance dashboard / analytics queries
- Parameterized analytical summary queries strictly respecting tenant scoping
- Summary retrieval across cost, latency, reliability, providers, models, tools, RAG, and guardrails
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.database.models import LLMOpsRollupModel
from aegisai.llmops.analytics.contracts import (
    CostAggregate,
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
from aegisai.llmops.registry.contracts import ScopeType


class LLMOpsAnalyticsRepository:
    """Repository managing persistence and retrieval of analytics rollups."""

    async def upsert_rollups(
        self,
        session: AsyncSession,
        rollups: Sequence[RollupRecord],
    ) -> int:
        """Idempotently insert or update analytics rollups in PostgreSQL using typed columns."""
        if not rollups:
            return 0

        inserted_count = 0
        for r in rollups:
            t_uuid = uuid.UUID(r.tenant_id) if r.tenant_id else None
            # Generate deterministic UUID from rollup_id
            r_uuid = uuid.uuid5(uuid.NAMESPACE_DNS, r.rollup_id)

            stmt = pg_insert(LLMOpsRollupModel).values(
                id=r_uuid,
                granularity=r.granularity.value,
                window_start=r.window_start,
                window_end=r.window_end,
                rollup_family=r.rollup_family.value,
                scope=r.scope_type.value,
                tenant_id=t_uuid,
                provider=r.provider,
                requested_model=r.requested_model,
                actual_model=r.actual_model,
                span_type=r.span_type,
                tool_name=r.tool_name,
                sample_count=r.sample_count,
                success_count=r.success_count,
                failure_count=r.failure_count,
                timeout_count=r.timeout_count,
                rate_limit_count=r.rate_limit_count,
                server_error_count=r.server_error_count,
                auth_failure_count=r.auth_failure_count,
                fallback_count=r.fallback_count,
                prompt_tokens=r.prompt_tokens,
                completion_tokens=r.completion_tokens,
                total_tokens=r.total_tokens,
                known_cost_usd=r.known_cost_usd,
                unknown_cost_count=r.unknown_cost_count,
                estimated_cost_usd=r.estimated_cost_usd,
                actual_reconciled_cost_usd=r.actual_reconciled_cost_usd,
                latency_avg_ms=r.latency_avg_ms,
                latency_min_ms=r.latency_min_ms,
                latency_max_ms=r.latency_max_ms,
                latency_p50_ms=r.latency_p50_ms,
                latency_p90_ms=r.latency_p90_ms,
                latency_p95_ms=r.latency_p95_ms,
                latency_p99_ms=r.latency_p99_ms,
                is_percentile_sample_valid=r.is_percentile_sample_valid,
                guardrail_block_count=r.guardrail_block_count,
                auth_denied_count=r.auth_denied_count,
                retrieved_chunks_sum=r.retrieved_chunks_sum,
                groundedness_sum=r.groundedness_sum,
                citation_validity_sum=r.citation_validity_sum,
                metrics_json=r.metrics_json or {},
            )

            # Idempotent upsert on primary key conflict
            update_dict: dict[str, Any] = {
                "sample_count": stmt.excluded.sample_count,
                "success_count": stmt.excluded.success_count,
                "failure_count": stmt.excluded.failure_count,
                "timeout_count": stmt.excluded.timeout_count,
                "rate_limit_count": stmt.excluded.rate_limit_count,
                "server_error_count": stmt.excluded.server_error_count,
                "auth_failure_count": stmt.excluded.auth_failure_count,
                "fallback_count": stmt.excluded.fallback_count,
                "prompt_tokens": stmt.excluded.prompt_tokens,
                "completion_tokens": stmt.excluded.completion_tokens,
                "total_tokens": stmt.excluded.total_tokens,
                "known_cost_usd": stmt.excluded.known_cost_usd,
                "unknown_cost_count": stmt.excluded.unknown_cost_count,
                "estimated_cost_usd": stmt.excluded.estimated_cost_usd,
                "actual_reconciled_cost_usd": stmt.excluded.actual_reconciled_cost_usd,
                "latency_avg_ms": stmt.excluded.latency_avg_ms,
                "latency_min_ms": stmt.excluded.latency_min_ms,
                "latency_max_ms": stmt.excluded.latency_max_ms,
                "latency_p50_ms": stmt.excluded.latency_p50_ms,
                "latency_p90_ms": stmt.excluded.latency_p90_ms,
                "latency_p95_ms": stmt.excluded.latency_p95_ms,
                "latency_p99_ms": stmt.excluded.latency_p99_ms,
                "is_percentile_sample_valid": stmt.excluded.is_percentile_sample_valid,
                "guardrail_block_count": stmt.excluded.guardrail_block_count,
                "auth_denied_count": stmt.excluded.auth_denied_count,
                "retrieved_chunks_sum": stmt.excluded.retrieved_chunks_sum,
                "groundedness_sum": stmt.excluded.groundedness_sum,
                "citation_validity_sum": stmt.excluded.citation_validity_sum,
                "metrics_json": stmt.excluded.metrics_json,
                "updated_at": sa.func.now(),
            }
            stmt = stmt.on_conflict_do_update(
                index_elements=[LLMOpsRollupModel.id],
                set_=update_dict,
            )

            await session.execute(stmt)
            inserted_count += 1

        await session.flush()
        return inserted_count

    async def get_cost_summary(
        self,
        session: AsyncSession,
        start_time: datetime,
        end_time: datetime,
        tenant_id: str | None = None,
        granularity: TimeGranularity = TimeGranularity.HOUR,
    ) -> CostAggregate:
        """Retrieve aggregated cost and token consumption from typed columns."""
        stmt = sa.select(LLMOpsRollupModel).where(
            LLMOpsRollupModel.granularity == granularity.value,
            LLMOpsRollupModel.rollup_family == RollupFamily.SYSTEM.value,
            LLMOpsRollupModel.window_start >= start_time,
            LLMOpsRollupModel.window_start < end_time,
        )
        if tenant_id:
            stmt = stmt.where(LLMOpsRollupModel.tenant_id == uuid.UUID(tenant_id))
        else:
            stmt = stmt.where(LLMOpsRollupModel.tenant_id.is_(None))

        res = await session.execute(stmt)
        rows = res.scalars().all()

        known_cost = sum(r.known_cost_usd for r in rows)
        unknown_cost_count = sum(r.unknown_cost_count for r in rows)
        prompt_tokens = sum(r.prompt_tokens for r in rows)
        completion_tokens = sum(r.completion_tokens for r in rows)
        total_tokens = sum(r.total_tokens for r in rows)
        sample_count = sum(r.sample_count for r in rows)

        return CostAggregate(
            period_start=start_time,
            period_end=end_time,
            granularity=granularity,
            scope=ScopeType.TENANT if tenant_id else ScopeType.GLOBAL,
            tenant_id=tenant_id,
            sample_count=sample_count,
            known_cost_usd=known_cost,
            unknown_cost_count=unknown_cost_count,
            estimated_cost_usd=known_cost,
            actual_reconciled_cost_usd=known_cost,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            is_valid_sample=True,
        )

    async def get_latency_summary(
        self,
        session: AsyncSession,
        start_time: datetime,
        end_time: datetime,
        tenant_id: str | None = None,
        granularity: TimeGranularity = TimeGranularity.HOUR,
    ) -> LatencyAggregate:
        """Retrieve aggregated latency percentiles and breakdown from typed columns."""
        stmt = sa.select(LLMOpsRollupModel).where(
            LLMOpsRollupModel.granularity == granularity.value,
            LLMOpsRollupModel.rollup_family == RollupFamily.SYSTEM.value,
            LLMOpsRollupModel.window_start >= start_time,
            LLMOpsRollupModel.window_start < end_time,
        )
        if tenant_id:
            stmt = stmt.where(LLMOpsRollupModel.tenant_id == uuid.UUID(tenant_id))
        else:
            stmt = stmt.where(LLMOpsRollupModel.tenant_id.is_(None))

        res = await session.execute(stmt)
        rows = res.scalars().all()

        total_samples = sum(r.sample_count for r in rows)
        is_valid = total_samples >= 30 and any(r.is_percentile_sample_valid for r in rows)

        p50s = [r.latency_p50_ms for r in rows if r.latency_p50_ms is not None]
        p90s = [r.latency_p90_ms for r in rows if r.latency_p90_ms is not None]
        p95s = [r.latency_p95_ms for r in rows if r.latency_p95_ms is not None]
        p99s = [r.latency_p99_ms for r in rows if r.latency_p99_ms is not None]
        avgs = [r.latency_avg_ms for r in rows if r.latency_avg_ms is not None]

        stage_breakdown: dict[str, list[float]] = {}
        for r in rows:
            if r.metrics_json:
                for stype, val in r.metrics_json.get("stage_breakdown", {}).items():
                    stage_breakdown.setdefault(stype, []).append(val)

        stages_avg = {
            stype: sum(vals) / len(vals) for stype, vals in stage_breakdown.items() if vals
        }

        return LatencyAggregate(
            period_start=start_time,
            period_end=end_time,
            granularity=granularity,
            scope=ScopeType.TENANT if tenant_id else ScopeType.GLOBAL,
            tenant_id=tenant_id,
            sample_count=total_samples,
            p50_ms=(sum(p50s) / len(p50s)) if (p50s and is_valid) else None,
            p90_ms=(sum(p90s) / len(p90s)) if (p90s and is_valid) else None,
            p95_ms=(sum(p95s) / len(p95s)) if (p95s and is_valid) else None,
            p99_ms=(sum(p99s) / len(p99s)) if (p99s and is_valid) else None,
            avg_ms=(sum(avgs) / len(avgs)) if avgs else None,
            is_valid_sample=is_valid,
            stage_breakdown=stages_avg,
        )

    async def get_reliability_summary(
        self,
        session: AsyncSession,
        start_time: datetime,
        end_time: datetime,
        tenant_id: str | None = None,
        granularity: TimeGranularity = TimeGranularity.HOUR,
    ) -> ReliabilityAggregate:
        """Retrieve aggregated execution reliability stats from typed columns."""
        stmt = sa.select(LLMOpsRollupModel).where(
            LLMOpsRollupModel.granularity == granularity.value,
            LLMOpsRollupModel.rollup_family == RollupFamily.SYSTEM.value,
            LLMOpsRollupModel.window_start >= start_time,
            LLMOpsRollupModel.window_start < end_time,
        )
        if tenant_id:
            stmt = stmt.where(LLMOpsRollupModel.tenant_id == uuid.UUID(tenant_id))
        else:
            stmt = stmt.where(LLMOpsRollupModel.tenant_id.is_(None))

        res = await session.execute(stmt)
        rows = res.scalars().all()

        sample_count = sum(r.sample_count for r in rows)
        success_count = sum(r.success_count for r in rows)
        failure_count = sum(r.failure_count for r in rows)
        timeout_count = sum(r.timeout_count for r in rows)
        p429_count = sum(r.rate_limit_count for r in rows)
        p5xx_count = sum(r.server_error_count for r in rows)
        auth_count = sum(r.auth_failure_count for r in rows)
        fallback_count = sum(r.fallback_count for r in rows)
        guardrail_block_count = sum(r.guardrail_block_count for r in rows)

        is_valid = sample_count >= 30
        success_rate = (success_count / sample_count) if (sample_count > 0 and is_valid) else None
        failure_rate = (failure_count / sample_count) if (sample_count > 0 and is_valid) else None
        timeout_rate = (timeout_count / sample_count) if (sample_count > 0 and is_valid) else None
        fallback_rate = (fallback_count / sample_count) if (sample_count > 0 and is_valid) else None

        return ReliabilityAggregate(
            period_start=start_time,
            period_end=end_time,
            granularity=granularity,
            scope=ScopeType.TENANT if tenant_id else ScopeType.GLOBAL,
            tenant_id=tenant_id,
            sample_count=sample_count,
            success_count=success_count,
            failure_count=failure_count,
            timeout_count=timeout_count,
            provider_429_count=p429_count,
            provider_5xx_count=p5xx_count,
            auth_failure_count=auth_count,
            fallback_count=fallback_count,
            tool_failure_count=0,
            guardrail_block_count=guardrail_block_count,
            success_rate=success_rate,
            failure_rate=failure_rate,
            timeout_rate=timeout_rate,
            fallback_rate=fallback_rate,
            is_valid_sample=is_valid,
        )

    async def get_provider_health(
        self,
        session: AsyncSession,
        start_time: datetime,
        end_time: datetime,
        tenant_id: str | None = None,
        provider: str | None = None,
    ) -> list[ProviderHealthAggregate]:
        """Retrieve provider operational health rollups from typed columns."""
        stmt = sa.select(LLMOpsRollupModel).where(
            LLMOpsRollupModel.rollup_family == RollupFamily.PROVIDER.value,
            LLMOpsRollupModel.window_start >= start_time,
            LLMOpsRollupModel.window_start < end_time,
        )
        if provider:
            stmt = stmt.where(LLMOpsRollupModel.provider == provider)
        if tenant_id:
            stmt = stmt.where(LLMOpsRollupModel.tenant_id == uuid.UUID(tenant_id))
        else:
            stmt = stmt.where(LLMOpsRollupModel.tenant_id.is_(None))

        res = await session.execute(stmt)
        rows = res.scalars().all()

        results: list[ProviderHealthAggregate] = []
        for r in rows:
            is_valid = r.is_percentile_sample_valid
            succ_rate = (
                (r.success_count / r.sample_count) if (r.sample_count > 0 and is_valid) else None
            )
            results.append(
                ProviderHealthAggregate(
                    provider=r.provider or "unknown",
                    period_start=r.window_start,
                    period_end=r.window_end,
                    granularity=TimeGranularity(r.granularity),
                    scope=ScopeType(r.scope),
                    tenant_id=str(r.tenant_id) if r.tenant_id else None,
                    sample_count=r.sample_count,
                    request_count=r.sample_count,
                    success_count=r.success_count,
                    error_429_count=r.rate_limit_count,
                    error_5xx_count=r.server_error_count,
                    timeout_count=r.timeout_count,
                    fallback_count=r.fallback_count,
                    avg_latency_ms=r.latency_avg_ms,
                    p95_latency_ms=r.latency_p95_ms,
                    known_cost_usd=r.known_cost_usd,
                    unknown_pricing_count=r.unknown_cost_count,
                    success_rate=succ_rate,
                    is_valid_sample=is_valid,
                )
            )
        return results

    async def get_model_health(
        self,
        session: AsyncSession,
        start_time: datetime,
        end_time: datetime,
        tenant_id: str | None = None,
        requested_model: str | None = None,
    ) -> list[ModelHealthAggregate]:
        """Retrieve model operational health rollups from typed columns."""
        stmt = sa.select(LLMOpsRollupModel).where(
            LLMOpsRollupModel.rollup_family == RollupFamily.MODEL.value,
            LLMOpsRollupModel.window_start >= start_time,
            LLMOpsRollupModel.window_start < end_time,
        )
        if requested_model:
            stmt = stmt.where(LLMOpsRollupModel.requested_model == requested_model)
        if tenant_id:
            stmt = stmt.where(LLMOpsRollupModel.tenant_id == uuid.UUID(tenant_id))
        else:
            stmt = stmt.where(LLMOpsRollupModel.tenant_id.is_(None))

        res = await session.execute(stmt)
        rows = res.scalars().all()

        results: list[ModelHealthAggregate] = []
        for r in rows:
            is_valid = r.is_percentile_sample_valid
            succ_rate = (
                (r.success_count / r.sample_count) if (r.sample_count > 0 and is_valid) else None
            )
            results.append(
                ModelHealthAggregate(
                    requested_model=r.requested_model or "unknown",
                    actual_model=r.actual_model,
                    provider=r.provider or "unknown",
                    period_start=r.window_start,
                    period_end=r.window_end,
                    granularity=TimeGranularity(r.granularity),
                    scope=ScopeType(r.scope),
                    tenant_id=str(r.tenant_id) if r.tenant_id else None,
                    sample_count=r.sample_count,
                    request_count=r.sample_count,
                    success_count=r.success_count,
                    success_rate=succ_rate,
                    p50_latency_ms=r.latency_p50_ms,
                    p95_latency_ms=r.latency_p95_ms,
                    prompt_tokens=r.prompt_tokens,
                    completion_tokens=r.completion_tokens,
                    total_tokens=r.total_tokens,
                    known_cost_usd=r.known_cost_usd,
                    unknown_pricing_count=r.unknown_cost_count,
                    fallback_count=r.fallback_count,
                    is_valid_sample=is_valid,
                )
            )
        return results

    async def get_tool_health(
        self,
        session: AsyncSession,
        start_time: datetime,
        end_time: datetime,
        tenant_id: str | None = None,
        tool_name: str | None = None,
    ) -> list[ToolAggregate]:
        """Retrieve tool execution rollups from typed columns."""
        stmt = sa.select(LLMOpsRollupModel).where(
            LLMOpsRollupModel.rollup_family == RollupFamily.TOOL.value,
            LLMOpsRollupModel.window_start >= start_time,
            LLMOpsRollupModel.window_start < end_time,
        )
        if tool_name:
            stmt = stmt.where(LLMOpsRollupModel.tool_name == tool_name)
        if tenant_id:
            stmt = stmt.where(LLMOpsRollupModel.tenant_id == uuid.UUID(tenant_id))
        else:
            stmt = stmt.where(LLMOpsRollupModel.tenant_id.is_(None))

        res = await session.execute(stmt)
        rows = res.scalars().all()

        results: list[ToolAggregate] = []
        for r in rows:
            results.append(
                ToolAggregate(
                    tool_name=r.tool_name or "unknown",
                    period_start=r.window_start,
                    period_end=r.window_end,
                    granularity=TimeGranularity(r.granularity),
                    scope=ScopeType(r.scope),
                    tenant_id=str(r.tenant_id) if r.tenant_id else None,
                    sample_count=r.sample_count,
                    invocation_count=r.sample_count,
                    success_count=r.success_count,
                    failure_count=r.failure_count,
                    timeout_count=r.timeout_count,
                    guardrail_block_count=r.guardrail_block_count,
                    auth_denied_count=r.auth_denied_count,
                    p50_latency_ms=r.latency_p50_ms,
                    p95_latency_ms=r.latency_p95_ms,
                    avg_latency_ms=r.latency_avg_ms,
                    is_valid_sample=r.is_percentile_sample_valid,
                )
            )
        return results

    async def get_rag_health(
        self,
        session: AsyncSession,
        start_time: datetime,
        end_time: datetime,
        tenant_id: str | None = None,
    ) -> RAGAggregate | None:
        """Retrieve RAG stage latency and retrieval rollups from typed columns."""
        stmt = sa.select(LLMOpsRollupModel).where(
            LLMOpsRollupModel.rollup_family == RollupFamily.RAG.value,
            LLMOpsRollupModel.window_start >= start_time,
            LLMOpsRollupModel.window_start < end_time,
        )
        if tenant_id:
            stmt = stmt.where(LLMOpsRollupModel.tenant_id == uuid.UUID(tenant_id))
        else:
            stmt = stmt.where(LLMOpsRollupModel.tenant_id.is_(None))

        res = await session.execute(stmt)
        rows = res.scalars().all()
        if not rows:
            return None

        by_stage: dict[str, LLMOpsRollupModel] = {r.span_type: r for r in rows if r.span_type}
        total_samples = sum(r.sample_count for r in rows)

        ret_row = by_stage.get("retrieval")
        avg_chunks = (
            (ret_row.retrieved_chunks_sum / ret_row.sample_count)
            if (ret_row and ret_row.sample_count > 0)
            else None
        )
        avg_groundedness = (
            (ret_row.groundedness_sum / ret_row.sample_count)
            if (ret_row and ret_row.sample_count > 0 and ret_row.groundedness_sum > 0)
            else None
        )
        avg_citation = (
            (ret_row.citation_validity_sum / ret_row.sample_count)
            if (ret_row and ret_row.sample_count > 0 and ret_row.citation_validity_sum > 0)
            else None
        )

        def _get_stage_p(st: str) -> tuple[float | None, float | None]:
            row = by_stage.get(st)
            if not row:
                return None, None
            return row.latency_p50_ms, row.latency_p95_ms

        emb_p50, emb_p95 = _get_stage_p("embedding")
        vec_p50, vec_p95 = _get_stage_p("vector_search")
        fts_p50, fts_p95 = _get_stage_p("fts")
        rrf_p50, rrf_p95 = _get_stage_p("rrf")
        rerank_p50, rerank_p95 = _get_stage_p("reranking")

        return RAGAggregate(
            period_start=start_time,
            period_end=end_time,
            granularity=TimeGranularity.HOUR,
            scope=ScopeType.TENANT if tenant_id else ScopeType.GLOBAL,
            tenant_id=tenant_id,
            sample_count=total_samples,
            embedding_latency_p50_ms=emb_p50,
            embedding_latency_p95_ms=emb_p95,
            vector_search_latency_p50_ms=vec_p50,
            vector_search_latency_p95_ms=vec_p95,
            fts_latency_p50_ms=fts_p50,
            fts_latency_p95_ms=fts_p95,
            rrf_latency_p50_ms=rrf_p50,
            rrf_latency_p95_ms=rrf_p95,
            reranking_latency_p50_ms=rerank_p50,
            reranking_latency_p95_ms=rerank_p95,
            retrieval_total_latency_p50_ms=ret_row.latency_p50_ms if ret_row else None,
            retrieval_total_latency_p95_ms=ret_row.latency_p95_ms if ret_row else None,
            avg_retrieved_chunks=avg_chunks,
            avg_groundedness=avg_groundedness,
            avg_citation_validity=avg_citation,
            is_valid_sample=total_samples >= 30,
        )

    async def get_guardrail_summary(
        self,
        session: AsyncSession,
        start_time: datetime,
        end_time: datetime,
        tenant_id: str | None = None,
    ) -> GuardrailAggregate | None:
        """Retrieve guardrail observational telemetry rollups from typed columns."""
        stmt = sa.select(LLMOpsRollupModel).where(
            LLMOpsRollupModel.rollup_family == RollupFamily.GUARDRAIL.value,
            LLMOpsRollupModel.window_start >= start_time,
            LLMOpsRollupModel.window_start < end_time,
        )
        if tenant_id:
            stmt = stmt.where(LLMOpsRollupModel.tenant_id == uuid.UUID(tenant_id))
        else:
            stmt = stmt.where(LLMOpsRollupModel.tenant_id.is_(None))

        res = await session.execute(stmt)
        rows = res.scalars().all()
        if not rows:
            return None

        total_evals = sum(r.sample_count for r in rows)
        in_blocks = sum(r.guardrail_block_count for r in rows if r.span_type == "input_guard")
        tool_blocks = sum(r.guardrail_block_count for r in rows if r.span_type == "tool_guard")
        out_blocks = sum(r.guardrail_block_count for r in rows if r.span_type == "output_guard")
        dlp_detects = sum(r.guardrail_block_count for r in rows if r.span_type == "dlp_redaction")
        total_blocks = in_blocks + tool_blocks + out_blocks

        return GuardrailAggregate(
            period_start=start_time,
            period_end=end_time,
            granularity=TimeGranularity.HOUR,
            scope=ScopeType.TENANT if tenant_id else ScopeType.GLOBAL,
            tenant_id=tenant_id,
            total_evaluations=total_evals,
            input_block_count=in_blocks,
            retrieval_suspicious_count=0,
            tool_block_count=tool_blocks,
            output_block_count=out_blocks,
            dlp_detection_count=dlp_detects,
            block_rate=(total_blocks / total_evals) if total_evals > 0 else None,
            sample_count=total_evals,
            is_valid_sample=total_evals >= 30,
        )
