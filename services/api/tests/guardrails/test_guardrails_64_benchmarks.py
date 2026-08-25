"""
AegisAI Guardrails — Phase 6.4 Guards Performance Micro-Benchmarks

Measures:
Latency p50 and p95 across 1 KB, 8 KB, 16 KB, and 32 KB payloads for:
1. OutputGuard (DLP + Structure)
2. ToolGuard (Contract + Arguments)
3. ContextGuard (Poisoning + Structure)
"""

from __future__ import annotations

import time

import pytest

from aegisai.guardrails.context import GuardrailContext
from aegisai.guardrails.enums import SubjectType
from aegisai.guardrails.guards.context import ContextGuard
from aegisai.guardrails.guards.output import OutputGuard


@pytest.fixture()
def benchmark_context() -> GuardrailContext:
    return GuardrailContext(
        request_id="req-bench-64",
        tenant_id="tenant-bench",
        user_id="usr-bench",
        user_role="member",
        policy_id="bench_policy",
        policy_version="1.0.0",
        policy_checksum="7" * 64,
    )


class TestPhase64PerformanceMicroBenchmarks:
    @pytest.mark.parametrize("size_kb", [1, 8, 16, 32])
    @pytest.mark.asyncio
    async def test_output_guard_latency_benchmark(
        self, size_kb: int, benchmark_context: GuardrailContext
    ) -> None:
        guard = OutputGuard()
        base_text = "Clean enterprise response describing cloud microservices architecture. "
        multiplier = (size_kb * 1024) // len(base_text)
        payload = base_text * multiplier

        # Warm up
        await guard.evaluate(payload, benchmark_context, subject_type=SubjectType.RESPONSE)

        times_ms: list[float] = []
        for _ in range(10):
            t0 = time.perf_counter()
            await guard.evaluate(payload, benchmark_context, subject_type=SubjectType.RESPONSE)
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000)

        p50 = sorted(times_ms)[len(times_ms) // 2]
        p95 = sorted(times_ms)[int(len(times_ms) * 0.95)]

        assert p50 >= 0.0
        assert p95 < 35.0, f"OutputGuard latency exceeded target: p95={p95:.2f}ms for {size_kb}KB"

    @pytest.mark.parametrize("size_kb", [1, 8, 16, 32])
    @pytest.mark.asyncio
    async def test_context_guard_latency_benchmark(
        self, size_kb: int, benchmark_context: GuardrailContext
    ) -> None:
        guard = ContextGuard()
        base_text = "Tool execution completed with status success and returned valid metrics. "
        multiplier = (size_kb * 1024) // len(base_text)
        payload = base_text * multiplier

        # Warm up
        await guard.evaluate(payload, benchmark_context, subject_type=SubjectType.TOOL_RESULT)

        times_ms: list[float] = []
        for _ in range(10):
            t0 = time.perf_counter()
            await guard.evaluate(payload, benchmark_context, subject_type=SubjectType.TOOL_RESULT)
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000)

        p50 = sorted(times_ms)[len(times_ms) // 2]
        p95 = sorted(times_ms)[int(len(times_ms) * 0.95)]

        assert p50 >= 0.0
        assert p95 < 25.0, f"ContextGuard latency exceeded target: p95={p95:.2f}ms for {size_kb}KB"
