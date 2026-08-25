"""
AegisAI — Agent Limits Engine

Deterministic limit evaluator enforcing:
- Reasoning iteration ceilings (pre-step model evaluation)
- Cumulative tool call limits (pre-step tool evaluation)
- Wall-clock timeout via monotonic clock injection
- Total cumulative token limits
- Cost budget limits with strict distinction between known and unknown cost
- Consecutive tool failure thresholds with reset on success
- Tool result character truncation and telemetry tracking
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict

from aegisai.agent.contracts import AgentLimits
from aegisai.agent.state import AgentExecutionState, TerminationReason
from aegisai.logging import get_logger

logger = get_logger(__name__)


# ─── Limit Check Result ───────────────────────────────────────────────────────


class LimitCheckResult(BaseModel):
    """Evaluation output from the limits engine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    is_exceeded: bool
    termination_reason: TerminationReason | None = None
    details: str = ""


# ─── Limits Engine Implementation ─────────────────────────────────────────────


class AgentLimitsEngine:
    """Evaluates agent execution metrics against configured AgentLimits."""

    def __init__(
        self,
        limits: AgentLimits,
        time_provider: Callable[[], float] | None = None,
    ) -> None:
        self.limits = limits
        self.time_provider = time_provider or time.monotonic

    def check_before_model_step(self, state: AgentExecutionState) -> LimitCheckResult:
        """Evaluate pre-step limits before initiating a new model reasoning cycle."""
        # 1. Check Wall-Clock Timeout (using monotonic clock)
        elapsed_seconds = self.time_provider() - state.start_monotonic_time
        if elapsed_seconds > self.limits.max_execution_time_seconds:
            return LimitCheckResult(
                is_exceeded=True,
                termination_reason=TerminationReason.TIMEOUT,
                details=(
                    f"Elapsed time ({elapsed_seconds:.2f}s) exceeds limit "
                    f"({self.limits.max_execution_time_seconds:.1f}s)."
                ),
            )

        # 2. Check Iteration Boundary (1-based: iteration > max_iterations)
        if state.current_iteration > self.limits.max_iterations:
            return LimitCheckResult(
                is_exceeded=True,
                termination_reason=TerminationReason.ITERATION_LIMIT,
                details=(
                    f"Iteration {state.current_iteration} exceeds max_iterations "
                    f"({self.limits.max_iterations})."
                ),
            )

        # 3. Check Token Ceiling
        if state.total_tokens_used > self.limits.max_tokens_total:
            return LimitCheckResult(
                is_exceeded=True,
                termination_reason=TerminationReason.TOKEN_LIMIT,
                details=(
                    f"Total tokens ({state.total_tokens_used}) exceeds max_tokens_total "
                    f"({self.limits.max_tokens_total})."
                ),
            )

        # 4. Check Cost Ceiling (Only enforced if cost is known)
        if state.cost_estimate.is_budget_exceeded(self.limits.max_cost_usd):
            return LimitCheckResult(
                is_exceeded=True,
                termination_reason=TerminationReason.COST_LIMIT,
                details=(
                    f"Estimated cost (${state.cost_estimate.cost_usd:.4f}) exceeds max_cost_usd "
                    f"(${self.limits.max_cost_usd:.2f})."
                ),
            )

        return LimitCheckResult(is_exceeded=False)

    def check_before_tool_execution(self, state: AgentExecutionState) -> LimitCheckResult:
        """Evaluate limits before executing a proposed tool call."""
        # 1. Check Execution Timeout
        elapsed_seconds = self.time_provider() - state.start_monotonic_time
        if elapsed_seconds > self.limits.max_execution_time_seconds:
            return LimitCheckResult(
                is_exceeded=True,
                termination_reason=TerminationReason.TIMEOUT,
                details=f"Elapsed time ({elapsed_seconds:.2f}s) exceeds limit.",
            )

        # 2. Check Tool Call Count Ceiling
        if state.total_tool_calls >= self.limits.max_tool_calls:
            return LimitCheckResult(
                is_exceeded=True,
                termination_reason=TerminationReason.TOOL_LIMIT,
                details=(
                    f"Total tool calls ({state.total_tool_calls}) reached max_tool_calls "
                    f"({self.limits.max_tool_calls})."
                ),
            )

        return LimitCheckResult(is_exceeded=False)

    def check_after_tool_step(self, state: AgentExecutionState) -> LimitCheckResult:
        """Evaluate limits immediately after a tool execution completes."""
        # 1. Check Consecutive Tool Failures
        if state.consecutive_tool_failures >= self.limits.max_consecutive_tool_failures:
            return LimitCheckResult(
                is_exceeded=True,
                termination_reason=TerminationReason.REPEATED_TOOL_FAILURE,
                details=(
                    f"Consecutive tool failures ({state.consecutive_tool_failures}) reached "
                    f"max ({self.limits.max_consecutive_tool_failures})."
                ),
            )

        return LimitCheckResult(is_exceeded=False)

    def record_tool_success(self, state: AgentExecutionState) -> None:
        """Reset consecutive tool failure count on successful tool execution."""
        state.consecutive_tool_failures = 0
        state.total_tool_calls += 1

    def record_tool_failure(self, state: AgentExecutionState) -> None:
        """Increment consecutive tool failure count on tool execution error."""
        state.consecutive_tool_failures += 1
        state.total_tool_calls += 1

    def sanitize_and_truncate_tool_result(self, raw_result_str: str) -> tuple[str, dict[str, Any]]:
        """Truncate oversized tool results and return telemetry metadata."""
        original_length = len(raw_result_str)
        max_chars = self.limits.max_tool_result_characters

        if original_length <= max_chars:
            return raw_result_str, {
                "is_truncated": False,
                "original_chars": original_length,
                "truncated_chars": original_length,
            }

        truncated = (
            raw_result_str[:max_chars]
            + f"\n... [TRUNCATED {original_length - max_chars} CHARACTERS]"
        )
        logger.warning(
            "tool_result_truncated",
            original_chars=original_length,
            max_chars=max_chars,
        )
        return truncated, {
            "is_truncated": True,
            "original_chars": original_length,
            "truncated_chars": max_chars,
        }
