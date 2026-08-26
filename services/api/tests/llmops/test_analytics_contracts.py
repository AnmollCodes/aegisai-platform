"""
AegisAI — LLMOps Phase 7.4 Analytics Contracts Unit Test Suite

Tests domain models, contracts, and mathematical structures:
- Frozen immutability across all analytics contracts
- RollupFamily taxonomy and typed first-class columns
- Unknown cost preservation (unknown != 0)
- Percentile calculation with N >= 30 sample size guards
- Model identity preservation (requested vs actual)
- Tool execution, RAG, and guardrail metrics
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from aegisai.llmops.analytics.aggregator import _calculate_percentile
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


class TestAnalyticsContracts:
    """Unit tests for Phase 7.4 analytics contracts and calculations."""

    def test_contract_immutability(self) -> None:
        """All analytics contract models must be frozen and immutable."""
        assert CostAggregate.model_config.get("frozen") is True
        assert LatencyAggregate.model_config.get("frozen") is True
        assert ReliabilityAggregate.model_config.get("frozen") is True
        assert ProviderHealthAggregate.model_config.get("frozen") is True
        assert ModelHealthAggregate.model_config.get("frozen") is True
        assert ToolAggregate.model_config.get("frozen") is True
        assert RAGAggregate.model_config.get("frozen") is True
        assert GuardrailAggregate.model_config.get("frozen") is True
        assert RollupRecord.model_config.get("frozen") is True

    def test_rollup_family_taxonomy(self) -> None:
        """Verify explicit rollup families prevent Cartesian explosion."""
        assert RollupFamily.SYSTEM == "SYSTEM"
        assert RollupFamily.PROVIDER == "PROVIDER"
        assert RollupFamily.MODEL == "MODEL"
        assert RollupFamily.TOOL == "TOOL"
        assert RollupFamily.RAG == "RAG"
        assert RollupFamily.GUARDRAIL == "GUARDRAIL"

    def test_percentile_calculation(self) -> None:
        """Verify mathematical percentile calculations."""
        # Empty
        assert _calculate_percentile([], 50.0) is None

        # Single item
        assert _calculate_percentile([100.0], 50.0) == 100.0

        # Uniform 1..100
        vals = [float(i) for i in range(1, 101)]
        p50 = _calculate_percentile(vals, 50.0)
        p95 = _calculate_percentile(vals, 95.0)
        p99 = _calculate_percentile(vals, 99.0)

        assert p50 == pytest.approx(50.5, 0.1)
        assert p95 == pytest.approx(95.05, 0.1)
        assert p99 == pytest.approx(99.01, 0.1)

    def test_cost_aggregate_unknown_preservation(self) -> None:
        """Unknown cost count must be explicitly tracked without zeroing."""
        now = datetime.now(UTC)
        cost_agg = CostAggregate(
            period_start=now,
            period_end=now,
            known_cost_usd=0.05,
            unknown_cost_count=12,
            prompt_tokens=500,
            completion_tokens=200,
            total_tokens=700,
        )

        assert cost_agg.known_cost_usd == 0.05
        assert cost_agg.unknown_cost_count == 12
        assert cost_agg.total_tokens == 700

    def test_model_health_preserves_requested_vs_actual(self) -> None:
        """ModelHealthAggregate distinguishes between requested and actual models."""
        now = datetime.now(UTC)
        m_agg = ModelHealthAggregate(
            requested_model="openrouter/auto",
            actual_model="nvidia/nemotron-3.5-lightning",
            provider="openrouter",
            period_start=now,
            period_end=now,
            request_count=10,
            success_count=10,
            prompt_tokens=1000,
            completion_tokens=500,
            total_tokens=1500,
        )

        assert m_agg.requested_model == "openrouter/auto"
        assert m_agg.actual_model == "nvidia/nemotron-3.5-lightning"
        assert m_agg.provider == "openrouter"

    def test_tool_aggregate_metrics(self) -> None:
        """ToolAggregate captures invocations, failures, timeouts, and security blocks."""
        now = datetime.now(UTC)
        t_agg = ToolAggregate(
            tool_name="web_search",
            period_start=now,
            period_end=now,
            invocation_count=20,
            success_count=18,
            failure_count=2,
            timeout_count=1,
            guardrail_block_count=1,
            auth_denied_count=0,
        )

        assert t_agg.tool_name == "web_search"
        assert t_agg.invocation_count == 20
        assert t_agg.success_count == 18
        assert t_agg.guardrail_block_count == 1

    def test_rag_aggregate_stage_latencies(self) -> None:
        """RAGAggregate records latency percentiles across every RAG stage."""
        now = datetime.now(UTC)
        rag_agg = RAGAggregate(
            period_start=now,
            period_end=now,
            embedding_latency_p50_ms=12.5,
            vector_search_latency_p50_ms=45.0,
            fts_latency_p50_ms=15.0,
            rrf_latency_p50_ms=5.0,
            reranking_latency_p50_ms=80.0,
            retrieval_total_latency_p50_ms=157.5,
            avg_retrieved_chunks=5.0,
            avg_groundedness=0.95,
            avg_citation_validity=0.98,
        )

        assert rag_agg.embedding_latency_p50_ms == 12.5
        assert rag_agg.reranking_latency_p50_ms == 80.0
        assert rag_agg.avg_groundedness == 0.95

    def test_guardrail_aggregate_observation(self) -> None:
        """GuardrailAggregate observes blocks without executing enforcement."""
        now = datetime.now(UTC)
        g_agg = GuardrailAggregate(
            period_start=now,
            period_end=now,
            total_evaluations=100,
            input_block_count=2,
            tool_block_count=1,
            output_block_count=0,
            dlp_detection_count=4,
            block_rate=0.03,
        )

        assert g_agg.total_evaluations == 100
        assert g_agg.input_block_count == 2
        assert g_agg.dlp_detection_count == 4
        assert g_agg.block_rate == 0.03

    def test_rollup_record_typed_columns(self) -> None:
        """RollupRecord supports all typed columns directly."""
        now = datetime.now(UTC)
        record = RollupRecord(
            rollup_id="test_rec_1",
            granularity=TimeGranularity.HOUR,
            window_start=now,
            window_end=now,
            rollup_family=RollupFamily.PROVIDER,
            provider="openrouter",
            sample_count=100,
            success_count=95,
            failure_count=5,
            timeout_count=2,
            rate_limit_count=3,
            server_error_count=0,
            auth_failure_count=0,
            fallback_count=1,
            prompt_tokens=10000,
            completion_tokens=5000,
            total_tokens=15000,
            known_cost_usd=0.25,
            unknown_cost_count=5,
            estimated_cost_usd=0.25,
            actual_reconciled_cost_usd=0.25,
            latency_avg_ms=120.5,
            latency_min_ms=50.0,
            latency_max_ms=450.0,
            latency_p50_ms=115.0,
            latency_p90_ms=200.0,
            latency_p95_ms=250.0,
            latency_p99_ms=400.0,
            is_percentile_sample_valid=True,
        )

        assert record.rollup_family == RollupFamily.PROVIDER
        assert record.sample_count == 100
        assert record.rate_limit_count == 3
        assert record.known_cost_usd == 0.25
        assert record.is_percentile_sample_valid is True
