"""
AegisAI — Agent State Machine Unit Tests

Tests:
- Complete legal state transition paths (Reasoning cycle, Tool execution cycle, Finalization)
- Strict illegal transition rejection and typed error reporting
- Terminal state protection (COMPLETED, FAILED, CANCELLED, LIMIT_EXCEEDED are irreversible)
- Application cancellation from active states
- Independent concurrent state machine transitions (no cross-run contamination)
"""

from __future__ import annotations

import asyncio

import pytest

from aegisai.agent.state import AgentExecutionState, AgentStatus, TerminationReason
from aegisai.agent.state_machine import (
    AgentStateMachine,
    IllegalStateTransitionError,
    TerminalStateError,
)


def _assert_status(sm: AgentStateMachine, expected: AgentStatus) -> None:
    assert sm.current_status == expected


class TestAgentStateMachineHappyPaths:
    """Validate standard legal transition paths."""

    def test_direct_answer_without_tools_path(self) -> None:
        state = AgentExecutionState(
            run_id="run-001",
            tenant_id="tenant-alpha",
            request_id="req-001",
            task="Direct question",
        )
        sm = AgentStateMachine(state)

        # RECEIVED -> VALIDATING
        sm.transition_to(AgentStatus.VALIDATING, reason="Schema check passed")
        _assert_status(sm, AgentStatus.VALIDATING)

        # VALIDATING -> THINKING
        sm.transition_to(AgentStatus.THINKING, reason="Initial model invocation")
        _assert_status(sm, AgentStatus.THINKING)

        # THINKING -> FINALIZING
        sm.transition_to(AgentStatus.FINALIZING, reason="Model provided direct answer")
        _assert_status(sm, AgentStatus.FINALIZING)

        # FINALIZING -> COMPLETED
        sm.transition_to(
            AgentStatus.COMPLETED,
            reason="Task finished",
            termination_reason=TerminationReason.TASK_COMPLETED,
        )
        _assert_status(sm, AgentStatus.COMPLETED)
        assert state.termination_reason == TerminationReason.TASK_COMPLETED
        assert len(state.transition_history) == 4

    def test_tool_calling_and_reasoning_cycle_path(self) -> None:
        state = AgentExecutionState(
            run_id="run-002",
            tenant_id="tenant-alpha",
            request_id="req-002",
            task="Multi-step research",
        )
        sm = AgentStateMachine(state)

        sm.transition_to(AgentStatus.VALIDATING)
        sm.transition_to(AgentStatus.THINKING)

        # Model requests tool
        sm.transition_to(AgentStatus.TOOL_VALIDATING, reason="Validating search_knowledge args")
        sm.transition_to(AgentStatus.TOOL_AUTHORIZING, reason="Checking tenant permissions")
        sm.transition_to(AgentStatus.TOOL_EXECUTING, reason="Executing search_knowledge")
        sm.transition_to(AgentStatus.TOOL_SUCCEEDED, reason="Tool execution returned 3 chunks")
        sm.transition_to(AgentStatus.EVALUATING_LIMITS, reason="Evaluating post-tool limits")

        # Limits ok -> loop back to THINKING
        sm.transition_to(AgentStatus.THINKING, reason="Model evaluating retrieved chunks")
        _assert_status(sm, AgentStatus.THINKING)

        # Model finalizes
        sm.transition_to(AgentStatus.FINALIZING)
        sm.transition_to(
            AgentStatus.COMPLETED,
            termination_reason=TerminationReason.TASK_COMPLETED,
        )
        _assert_status(sm, AgentStatus.COMPLETED)

    def test_tool_failure_recovery_path(self) -> None:
        state = AgentExecutionState(
            run_id="run-003",
            tenant_id="tenant-alpha",
            request_id="req-003",
            task="Tool failure handling",
        )
        sm = AgentStateMachine(state)

        sm.transition_to(AgentStatus.VALIDATING)
        sm.transition_to(AgentStatus.THINKING)
        sm.transition_to(AgentStatus.TOOL_VALIDATING)
        sm.transition_to(AgentStatus.TOOL_AUTHORIZING)
        sm.transition_to(AgentStatus.TOOL_EXECUTING)

        # Tool fails -> TOOL_FAILED -> EVALUATING_LIMITS -> THINKING (Model retries)
        sm.transition_to(AgentStatus.TOOL_FAILED, reason="Tool execution timed out")
        _assert_status(sm, AgentStatus.TOOL_FAILED)

        sm.transition_to(AgentStatus.EVALUATING_LIMITS)
        sm.transition_to(AgentStatus.THINKING, reason="Informing model of tool timeout")
        _assert_status(sm, AgentStatus.THINKING)


class TestAgentStateMachineIllegalTransitions:
    """Validate that invalid transitions raise typed errors and protect state."""

    def test_cannot_skip_validation_to_executing(self) -> None:
        state = AgentExecutionState(
            run_id="run-err-1",
            tenant_id="tenant-alpha",
            request_id="req-err-1",
            task="Illegal jump",
        )
        sm = AgentStateMachine(state)

        with pytest.raises(IllegalStateTransitionError) as exc:
            sm.transition_to(AgentStatus.TOOL_EXECUTING)
        assert exc.value.current_status == AgentStatus.RECEIVED
        assert exc.value.target_status == AgentStatus.TOOL_EXECUTING
        assert state.status == AgentStatus.RECEIVED

    def test_cannot_jump_from_thinking_directly_to_executing(self) -> None:
        state = AgentExecutionState(
            run_id="run-err-2",
            tenant_id="tenant-alpha",
            request_id="req-err-2",
            task="Unchecked tool call",
        )
        sm = AgentStateMachine(state)
        sm.transition_to(AgentStatus.VALIDATING)
        sm.transition_to(AgentStatus.THINKING)

        # Model CANNOT jump straight to TOOL_EXECUTING without TOOL_VALIDATING
        with pytest.raises(IllegalStateTransitionError):
            sm.transition_to(AgentStatus.TOOL_EXECUTING)

    def test_terminal_state_cannot_transition(self) -> None:
        state = AgentExecutionState(
            run_id="run-term-1",
            tenant_id="tenant-alpha",
            request_id="req-term-1",
            task="Terminal test",
        )
        sm = AgentStateMachine(state)
        sm.transition_to(AgentStatus.VALIDATING)
        sm.transition_to(AgentStatus.FAILED, termination_reason=TerminationReason.INVALID_REQUEST)

        # Attempt to transition out of FAILED
        with pytest.raises(TerminalStateError) as exc:
            sm.transition_to(AgentStatus.THINKING)
        assert "is terminal" in str(exc.value)
        assert state.status == AgentStatus.FAILED


class TestAgentCancellation:
    """Validate cancellation behavior from active states."""

    @pytest.mark.parametrize(
        "active_status",
        [
            AgentStatus.RECEIVED,
            AgentStatus.VALIDATING,
            AgentStatus.THINKING,
            AgentStatus.TOOL_VALIDATING,
            AgentStatus.TOOL_AUTHORIZING,
            AgentStatus.TOOL_EXECUTING,
            AgentStatus.EVALUATING_LIMITS,
            AgentStatus.FINALIZING,
        ],
    )
    def test_cancel_from_active_status(self, active_status: AgentStatus) -> None:
        state = AgentExecutionState(
            run_id="run-cancel",
            tenant_id="tenant-alpha",
            request_id="req-cancel",
            task="Cancel test",
            status=active_status,
        )
        sm = AgentStateMachine(state)

        sm.cancel(reason="Client disconnected")
        assert state.status == AgentStatus.CANCELLED
        assert state.termination_reason == TerminationReason.CANCELLED

        # Once cancelled, no further transitions allowed
        with pytest.raises(TerminalStateError):
            sm.transition_to(AgentStatus.THINKING)


class TestStateMachineConcurrency:
    """Validate that independent state machine instances do not share state."""

    @pytest.mark.asyncio
    async def test_concurrent_state_machines_isolation(self) -> None:
        async def run_state_machine(run_id: str, tenant_id: str) -> AgentExecutionState:
            state = AgentExecutionState(
                run_id=run_id,
                tenant_id=tenant_id,
                request_id=f"req-{run_id}",
                task=f"Task for {run_id}",
            )
            sm = AgentStateMachine(state)
            sm.transition_to(AgentStatus.VALIDATING)
            await asyncio.sleep(0.01)
            sm.transition_to(AgentStatus.THINKING)
            await asyncio.sleep(0.01)
            sm.transition_to(AgentStatus.FINALIZING)
            sm.transition_to(
                AgentStatus.COMPLETED, termination_reason=TerminationReason.TASK_COMPLETED
            )
            return state

        runs = [run_state_machine(f"run-{i}", f"tenant-{i}") for i in range(10)]
        results = await asyncio.gather(*runs)

        assert len(results) == 10
        assert len({r.run_id for r in results}) == 10
        assert all(r.status == AgentStatus.COMPLETED for r in results)
        assert all(len(r.transition_history) == 4 for r in results)
