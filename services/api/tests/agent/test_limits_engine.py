"""
AegisAI — Agent Limits Engine Unit Tests

Tests:
- Pre-step and Post-step boundary checks
- Iteration limit exact boundary (max_iterations=5 allows 1..5, halts at 6)
- Tool call count exact boundary (max_tool_calls=10 allows 1..10, halts at 11)
- Wall-clock timeout via injected monotonic time provider (zero sleep)
- Cumulative token ceiling enforcement
- Cost ceiling with known cost vs unknown cost policy
- Consecutive tool failure counter and reset on success
- Tool result size truncation and telemetry metadata
"""

from __future__ import annotations

from aegisai.agent.contracts import AgentLimits, CostEstimate
from aegisai.agent.limits import AgentLimitsEngine
from aegisai.agent.state import AgentExecutionState, TerminationReason


class MockClock:
    """Deterministic monotonic clock for zero-sleep timeout testing."""

    def __init__(self, start_time: float = 1000.0) -> None:
        self.current_time = start_time

    def now(self) -> float:
        return self.current_time

    def advance(self, seconds: float) -> None:
        self.current_time += seconds


class TestAgentLimitsEngineBoundaries:
    """Validate strict numeric boundary enforcement."""

    def test_iteration_limit_exact_boundary(self) -> None:
        limits = AgentLimits(max_iterations=5)
        clock = MockClock()
        engine = AgentLimitsEngine(limits=limits, time_provider=clock.now)

        state = AgentExecutionState(
            run_id="run-iter",
            tenant_id="tenant-alpha",
            request_id="req-iter",
            task="Iter test",
            start_monotonic_time=clock.now(),
        )

        # Iterations 1 through 5 are permitted
        for i in range(1, 6):
            state.current_iteration = i
            result = engine.check_before_model_step(state)
            assert result.is_exceeded is False

        # Iteration 6 exceeds limit
        state.current_iteration = 6
        result = engine.check_before_model_step(state)
        assert result.is_exceeded is True
        assert result.termination_reason == TerminationReason.ITERATION_LIMIT
        assert "Iteration 6 exceeds max_iterations (5)" in result.details

    def test_tool_call_limit_exact_boundary(self) -> None:
        limits = AgentLimits(max_tool_calls=3)
        clock = MockClock()
        engine = AgentLimitsEngine(limits=limits, time_provider=clock.now)

        state = AgentExecutionState(
            run_id="run-tools",
            tenant_id="tenant-alpha",
            request_id="req-tools",
            task="Tool limit test",
            start_monotonic_time=clock.now(),
        )

        # Tool calls 0, 1, 2 permitted (under max 3)
        state.total_tool_calls = 0
        assert engine.check_before_tool_execution(state).is_exceeded is False

        state.total_tool_calls = 2
        assert engine.check_before_tool_execution(state).is_exceeded is False

        # Attempting 4th tool call when 3 already executed
        state.total_tool_calls = 3
        result = engine.check_before_tool_execution(state)
        assert result.is_exceeded is True
        assert result.termination_reason == TerminationReason.TOOL_LIMIT
        assert "Total tool calls (3) reached max_tool_calls (3)" in result.details

    def test_execution_timeout_boundary(self) -> None:
        limits = AgentLimits(max_execution_time_seconds=30.0)
        clock = MockClock(start_time=100.0)
        engine = AgentLimitsEngine(limits=limits, time_provider=clock.now)

        state = AgentExecutionState(
            run_id="run-time",
            tenant_id="tenant-alpha",
            request_id="req-time",
            task="Timeout test",
            start_monotonic_time=clock.now(),
        )

        # 25 seconds elapsed -> OK
        clock.advance(25.0)
        assert engine.check_before_model_step(state).is_exceeded is False

        # 31 seconds elapsed -> Exceeded
        clock.advance(6.0)
        result = engine.check_before_model_step(state)
        assert result.is_exceeded is True
        assert result.termination_reason == TerminationReason.TIMEOUT
        assert "Elapsed time (31.00s) exceeds limit (30.0s)" in result.details

    def test_token_ceiling_boundary(self) -> None:
        limits = AgentLimits(max_tokens_total=5000)
        clock = MockClock()
        engine = AgentLimitsEngine(limits=limits, time_provider=clock.now)

        state = AgentExecutionState(
            run_id="run-tok",
            tenant_id="tenant-alpha",
            request_id="req-tok",
            task="Token test",
            start_monotonic_time=clock.now(),
            total_tokens_used=4999,
        )
        assert engine.check_before_model_step(state).is_exceeded is False

        state.total_tokens_used = 5001
        result = engine.check_before_model_step(state)
        assert result.is_exceeded is True
        assert result.termination_reason == TerminationReason.TOKEN_LIMIT

    def test_cost_ceiling_known_vs_unknown(self) -> None:
        limits = AgentLimits(max_cost_usd=0.50)
        clock = MockClock()
        engine = AgentLimitsEngine(limits=limits, time_provider=clock.now)

        # 1. Known cost within budget
        state_ok = AgentExecutionState(
            run_id="run-c1",
            tenant_id="tenant-alpha",
            request_id="req-c1",
            task="Cost test",
            start_monotonic_time=clock.now(),
            cost_estimate=CostEstimate(is_known=True, cost_usd=0.45),
        )
        assert engine.check_before_model_step(state_ok).is_exceeded is False

        # 2. Known cost exceeding budget
        state_over = AgentExecutionState(
            run_id="run-c2",
            tenant_id="tenant-alpha",
            request_id="req-c2",
            task="Cost test",
            start_monotonic_time=clock.now(),
            cost_estimate=CostEstimate(is_known=True, cost_usd=0.55),
        )
        res_over = engine.check_before_model_step(state_over)
        assert res_over.is_exceeded is True
        assert res_over.termination_reason == TerminationReason.COST_LIMIT

        # 3. Unknown cost policy
        state_unk = AgentExecutionState(
            run_id="run-c3",
            tenant_id="tenant-alpha",
            request_id="req-c3",
            task="Cost test",
            start_monotonic_time=clock.now(),
            cost_estimate=CostEstimate(is_known=False, cost_usd=None),
        )
        # Unknown cost does not crash or fake $0.00
        res_unk = engine.check_before_model_step(state_unk)
        assert res_unk.is_exceeded is False
        assert state_unk.cost_estimate.is_known is False

    def test_consecutive_tool_failures_boundary_and_reset(self) -> None:
        limits = AgentLimits(max_consecutive_tool_failures=3)
        clock = MockClock()
        engine = AgentLimitsEngine(limits=limits, time_provider=clock.now)

        state = AgentExecutionState(
            run_id="run-fails",
            tenant_id="tenant-alpha",
            request_id="req-fails",
            task="Failure test",
            start_monotonic_time=clock.now(),
        )

        # Failure 1 and 2
        engine.record_tool_failure(state)
        assert state.consecutive_tool_failures == 1
        assert engine.check_after_tool_step(state).is_exceeded is False

        engine.record_tool_failure(state)
        assert state.consecutive_tool_failures == 2
        assert engine.check_after_tool_step(state).is_exceeded is False

        # Success resets consecutive failures to 0
        engine.record_tool_success(state)
        assert state.consecutive_tool_failures == 0

        # Now 3 consecutive failures
        engine.record_tool_failure(state)
        engine.record_tool_failure(state)
        engine.record_tool_failure(state)
        assert state.consecutive_tool_failures == 3

        result = engine.check_after_tool_step(state)
        assert result.is_exceeded is True
        assert result.termination_reason == TerminationReason.REPEATED_TOOL_FAILURE

    def test_tool_result_size_truncation_telemetry(self) -> None:
        limits = AgentLimits(max_tool_result_characters=100)
        clock = MockClock()
        engine = AgentLimitsEngine(limits=limits, time_provider=clock.now)

        short_result = "Short response under 100 chars."
        sanitized1, meta1 = engine.sanitize_and_truncate_tool_result(short_result)
        assert sanitized1 == short_result
        assert meta1["is_truncated"] is False
        assert meta1["original_chars"] == len(short_result)

        long_result = "A" * 250
        sanitized2, meta2 = engine.sanitize_and_truncate_tool_result(long_result)
        assert len(sanitized2) == 100 + len("\n... [TRUNCATED 150 CHARACTERS]")
        assert meta2["is_truncated"] is True
        assert meta2["original_chars"] == 250
        assert meta2["truncated_chars"] == 100
