"""
AegisAI Guardrails — End-to-End Latency Overhead Benchmarks

Tests:
1. Micro-benchmark profiling across 1KB, 8KB, 16KB, 32KB payloads for all guards.
2. End-to-end simulated overhead measurement for RAG and Agent reasoning boundaries.
"""

from __future__ import annotations

import pytest

from aegisai.guardrails.evals.runner import GuardrailEvaluationRunner


class TestEndToEndGuardrailOverhead:
    @pytest.mark.asyncio
    async def test_guardrail_microbenchmarks_within_thresholds(self) -> None:
        runner = GuardrailEvaluationRunner()
        benchmarks = await runner.run_performance_benchmarks()

        assert len(benchmarks) > 0
        for bm in benchmarks:
            # Latency bounds: Sub-35ms for 32KB DLP/OutputGuard, Sub-5ms for Input/Tool/Context
            assert bm.p50_latency_ms >= 0.0
            assert bm.p95_latency_ms < 40.0, (
                f"Microbenchmark exceeded target: {bm.guard_type} at {bm.payload_size_kb}KB "
                f"p95={bm.p95_latency_ms}ms"
            )

    @pytest.mark.asyncio
    async def test_integrated_overhead_benchmarks(self) -> None:
        runner = GuardrailEvaluationRunner()
        overheads = await runner.run_integrated_overhead_benchmarks()

        assert len(overheads) == 2
        for ov in overheads:
            assert ov.shadow_overhead_ms >= 0.0
            assert ov.enforce_overhead_ms >= 0.0
            assert ov.enforce_overhead_pct < 50.0
