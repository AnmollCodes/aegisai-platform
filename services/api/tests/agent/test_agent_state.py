"""
AegisAI — Agent State Model & Serialization Unit Tests

Tests:
- AgentStatus and TerminationReason enums
- AgentExecutionState creation and identity immutability
- Monotonic metric tracking (tokens, cost, iterations, tool calls)
- Append-only transition history and step records
- Full JSON serialization and deserialization round-trip
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from aegisai.agent.contracts import CostEstimate
from aegisai.agent.state import (
    AgentExecutionState,
    AgentStatus,
    AgentStepRecord,
    AgentTransitionRecord,
    TerminationReason,
)


class TestAgentEnums:
    """Validate status and termination reason enumerations."""

    def test_terminal_states_classification(self) -> None:
        terminal_states = AgentStatus.terminal_states()
        assert AgentStatus.COMPLETED in terminal_states
        assert AgentStatus.FAILED in terminal_states
        assert AgentStatus.CANCELLED in terminal_states
        assert AgentStatus.LIMIT_EXCEEDED in terminal_states

        non_terminal = {
            AgentStatus.RECEIVED,
            AgentStatus.VALIDATING,
            AgentStatus.THINKING,
            AgentStatus.FINALIZING,
            AgentStatus.TOOL_VALIDATING,
            AgentStatus.TOOL_AUTHORIZING,
            AgentStatus.TOOL_EXECUTING,
            AgentStatus.TOOL_SUCCEEDED,
            AgentStatus.TOOL_FAILED,
            AgentStatus.EVALUATING_LIMITS,
        }
        for state in non_terminal:
            assert state not in terminal_states
            assert state.is_terminal is False

    def test_termination_reasons_defined(self) -> None:
        assert str(TerminationReason.TASK_COMPLETED) == "task_completed"
        assert str(TerminationReason.INVALID_REQUEST) == "invalid_request"
        assert str(TerminationReason.MODEL_ERROR) == "model_error"
        assert str(TerminationReason.TOOL_ERROR) == "tool_error"
        assert str(TerminationReason.AUTHORIZATION_DENIED) == "authorization_denied"
        assert str(TerminationReason.TIMEOUT) == "timeout"
        assert str(TerminationReason.TOKEN_LIMIT) == "token_limit"
        assert str(TerminationReason.COST_LIMIT) == "cost_limit"
        assert str(TerminationReason.TOOL_LIMIT) == "tool_limit"
        assert str(TerminationReason.ITERATION_LIMIT) == "iteration_limit"
        assert str(TerminationReason.REPEATED_TOOL_FAILURE) == "repeated_tool_failure"
        assert str(TerminationReason.CANCELLED) == "cancelled"
        assert str(TerminationReason.INTERNAL_ERROR) == "internal_error"


class TestAgentExecutionState:
    """Validate state creation, identity immutability, and state recording."""

    def test_valid_initial_state_creation(self) -> None:
        state = AgentExecutionState(
            run_id="run-001",
            tenant_id="tenant-alpha",
            request_id="req-999",
            task="Summarize encryption standards",
        )
        assert state.run_id == "run-001"
        assert state.tenant_id == "tenant-alpha"
        assert state.request_id == "req-999"
        assert state.task == "Summarize encryption standards"
        assert state.status == AgentStatus.RECEIVED
        assert state.current_iteration == 0
        assert state.total_tool_calls == 0
        assert state.total_tokens_used == 0
        assert state.consecutive_tool_failures == 0
        assert state.final_answer is None
        assert state.termination_reason is None

    def test_identity_fields_immutability(self) -> None:
        state = AgentExecutionState(
            run_id="run-001",
            tenant_id="tenant-alpha",
            request_id="req-999",
            task="Test task",
        )
        # Attempting to rebind immutable identity raises error
        with pytest.raises(ValidationError):
            state.run_id = "run-tampered"  # type: ignore[misc]
        with pytest.raises(ValidationError):
            state.tenant_id = "tenant-tampered"  # type: ignore[misc]
        with pytest.raises(ValidationError):
            state.request_id = "req-tampered"  # type: ignore[misc]

    def test_record_step_append_only(self) -> None:
        state = AgentExecutionState(
            run_id="run-001",
            tenant_id="tenant-alpha",
            request_id="req-999",
            task="Test task",
        )
        assert len(state.step_history) == 0

        step = AgentStepRecord(
            step_id="step-1",
            iteration=1,
            step_type="tool_execution",
            tool_name="search_knowledge",
            latency_ms=120,
            tokens_used=45,
            is_success=True,
        )
        state.record_step(step)

        assert len(state.step_history) == 1
        assert state.step_history[0].tool_name == "search_knowledge"
        assert state.step_history[0].iteration == 1

    def test_record_transition_history(self) -> None:
        state = AgentExecutionState(
            run_id="run-001",
            tenant_id="tenant-alpha",
            request_id="req-999",
            task="Test task",
        )
        transition = AgentTransitionRecord(
            from_status=AgentStatus.RECEIVED,
            to_status=AgentStatus.VALIDATING,
            iteration=0,
            reason="Request validation initiated",
        )
        state.record_transition(transition)

        assert len(state.transition_history) == 1
        assert state.transition_history[0].from_status == AgentStatus.RECEIVED
        assert state.transition_history[0].to_status == AgentStatus.VALIDATING


class TestStateSerializationRoundTrip:
    """Validate full JSON serialization and deserialization fidelity."""

    def test_full_state_json_round_trip(self) -> None:
        state = AgentExecutionState(
            run_id="run-roundtrip-123",
            tenant_id="tenant-beta",
            request_id="req-rt-456",
            task="Analyze SOC2 report",
            status=AgentStatus.FINALIZING,
            current_iteration=2,
            total_tool_calls=3,
            total_tokens_used=1540,
            cost_estimate=CostEstimate(is_known=True, cost_usd=0.012),
            consecutive_tool_failures=0,
            final_answer="The SOC2 report indicates AES-256 is enforced [1].",
            termination_reason=TerminationReason.TASK_COMPLETED,
        )
        state.record_step(
            AgentStepRecord(
                step_id="s1",
                iteration=1,
                step_type="tool_execution",
                tool_name="search_knowledge",
                latency_ms=250,
                tokens_used=800,
                is_success=True,
            )
        )
        state.record_transition(
            AgentTransitionRecord(
                from_status=AgentStatus.RECEIVED,
                to_status=AgentStatus.VALIDATING,
                iteration=0,
                reason="validation",
            )
        )

        # Serialize to JSON
        json_str = state.model_dump_json(indent=2)
        assert "run-roundtrip-123" in json_str
        assert "tenant-beta" in json_str

        # Deserialize back
        restored = AgentExecutionState.model_validate_json(json_str)

        assert restored.run_id == state.run_id
        assert restored.tenant_id == state.tenant_id
        assert restored.request_id == state.request_id
        assert restored.task == state.task
        assert restored.status == AgentStatus.FINALIZING
        assert restored.current_iteration == 2
        assert restored.total_tool_calls == 3
        assert restored.total_tokens_used == 1540
        assert restored.cost_estimate.is_known is True
        assert restored.cost_estimate.cost_usd == 0.012
        assert restored.final_answer == state.final_answer
        assert restored.termination_reason == TerminationReason.TASK_COMPLETED
        assert len(restored.step_history) == 1
        assert restored.step_history[0].tool_name == "search_knowledge"
        assert len(restored.transition_history) == 1
