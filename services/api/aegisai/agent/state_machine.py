"""
AegisAI — Agent State Machine

Governs deterministic state transitions, transition invariants, and terminal state protection.

Invariants:
- All valid transitions are explicitly declared in the transition matrix.
- Terminal states (COMPLETED, FAILED, CANCELLED, LIMIT_EXCEEDED) can never transition.
- All state changes produce an immutable AgentTransitionRecord in state history.
- Cancellation is permitted from any non-terminal state.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import ClassVar

from aegisai.agent.contracts import AgentRuntimeError
from aegisai.agent.state import (
    AgentExecutionState,
    AgentStatus,
    AgentTransitionRecord,
    TerminationReason,
)
from aegisai.errors import ErrorCode
from aegisai.logging import get_logger

logger = get_logger(__name__)


# ─── Typed Exceptions ─────────────────────────────────────────────────────────


class IllegalStateTransitionError(AgentRuntimeError):
    """Raised when attempting an unauthorized or illegal state machine transition."""

    code: str = ErrorCode.BAD_REQUEST
    status_code: int = 400

    def __init__(
        self,
        current_status: AgentStatus,
        target_status: AgentStatus,
        reason: str = "Transition not permitted",
    ) -> None:
        self.current_status = current_status
        self.target_status = target_status
        super().__init__(
            message=(
                f"Illegal state transition from '{current_status}' to '{target_status}': {reason}"
            ),
            details={
                "current_status": current_status.value,
                "target_status": target_status.value,
                "reason": reason,
            },
        )


class TerminalStateError(AgentRuntimeError):
    """Raised when attempting to transition out of an already terminal state."""

    code: str = ErrorCode.CONFLICT
    status_code: int = 409

    def __init__(self, current_status: AgentStatus) -> None:
        super().__init__(
            message=f"State '{current_status}' is terminal and cannot be transitioned.",
            details={"terminal_status": current_status.value},
        )


# ─── State Machine Implementation ─────────────────────────────────────────────


class AgentStateMachine:
    """Manages and validates state transitions for an AgentExecutionState instance."""

    # ─── Legal Transition Matrix ──────────────────────────────────────────────
    LEGAL_TRANSITIONS: ClassVar[dict[AgentStatus, set[AgentStatus]]] = {
        # Setup Phase
        AgentStatus.RECEIVED: {
            AgentStatus.VALIDATING,
            AgentStatus.CANCELLED,
            AgentStatus.FAILED,
        },
        AgentStatus.VALIDATING: {
            AgentStatus.THINKING,
            AgentStatus.FAILED,
            AgentStatus.CANCELLED,
        },
        # Reasoning & Planning Loop
        AgentStatus.THINKING: {
            AgentStatus.FINALIZING,
            AgentStatus.TOOL_VALIDATING,
            AgentStatus.FAILED,
            AgentStatus.CANCELLED,
            AgentStatus.LIMIT_EXCEEDED,
        },
        # Tool Execution Sub-Cycle
        AgentStatus.TOOL_VALIDATING: {
            AgentStatus.TOOL_AUTHORIZING,
            AgentStatus.TOOL_FAILED,
            AgentStatus.LIMIT_EXCEEDED,
            AgentStatus.CANCELLED,
        },
        AgentStatus.TOOL_AUTHORIZING: {
            AgentStatus.TOOL_EXECUTING,
            AgentStatus.TOOL_FAILED,
            AgentStatus.LIMIT_EXCEEDED,
            AgentStatus.CANCELLED,
        },
        AgentStatus.TOOL_EXECUTING: {
            AgentStatus.TOOL_SUCCEEDED,
            AgentStatus.TOOL_FAILED,
            AgentStatus.CANCELLED,
        },
        AgentStatus.TOOL_SUCCEEDED: {
            AgentStatus.EVALUATING_LIMITS,
            AgentStatus.CANCELLED,
        },
        AgentStatus.TOOL_FAILED: {
            AgentStatus.EVALUATING_LIMITS,
            AgentStatus.CANCELLED,
        },
        # Governance Evaluation
        AgentStatus.EVALUATING_LIMITS: {
            AgentStatus.THINKING,
            AgentStatus.TOOL_VALIDATING,
            AgentStatus.LIMIT_EXCEEDED,
            AgentStatus.FAILED,
            AgentStatus.CANCELLED,
        },
        # Output Finalization
        AgentStatus.FINALIZING: {
            AgentStatus.COMPLETED,
            AgentStatus.FAILED,
            AgentStatus.CANCELLED,
        },
        # Terminal States (Empty Outbound Sets)
        AgentStatus.COMPLETED: set(),
        AgentStatus.FAILED: set(),
        AgentStatus.CANCELLED: set(),
        AgentStatus.LIMIT_EXCEEDED: set(),
    }

    def __init__(self, state: AgentExecutionState) -> None:
        self.state = state

    @property
    def current_status(self) -> AgentStatus:
        """Return the current lifecycle status of the agent run."""
        return self.state.status

    @property
    def is_terminal(self) -> bool:
        """Return True if the state has reached a terminal status."""
        return self.state.status.is_terminal

    def transition_to(
        self,
        target_status: AgentStatus,
        reason: str = "",
        termination_reason: TerminationReason | None = None,
    ) -> None:
        """Execute and record a verified state machine transition."""
        current = self.state.status

        # 1. Guard against resurrection from terminal states
        if current.is_terminal:
            raise TerminalStateError(current)

        # 2. Check legality in transition matrix
        allowed_targets = self.LEGAL_TRANSITIONS.get(current, set())
        if target_status not in allowed_targets:
            logger.warning(
                "illegal_agent_state_transition_attempted",
                run_id=self.state.run_id,
                tenant_id=self.state.tenant_id,
                current_status=current.value,
                target_status=target_status.value,
                reason=reason,
            )
            raise IllegalStateTransitionError(
                current_status=current,
                target_status=target_status,
                reason=reason or "Disallowed by state machine transition matrix",
            )

        # 3. Apply state transition
        self.state.status = target_status
        if termination_reason is not None:
            self.state.termination_reason = termination_reason

        if target_status.is_terminal:
            self.state.completed_at = datetime.now(UTC)

        # 4. Append audit record to transition history
        record = AgentTransitionRecord(
            from_status=current,
            to_status=target_status,
            iteration=self.state.current_iteration,
            reason=reason,
        )
        self.state.record_transition(record)

        logger.info(
            "agent_state_transitioned",
            run_id=self.state.run_id,
            tenant_id=self.state.tenant_id,
            from_status=current.value,
            to_status=target_status.value,
            iteration=self.state.current_iteration,
            reason=reason,
        )

    def cancel(self, reason: str = "Cancelled by application request") -> None:
        """Explicitly cancel an active agent run from application control."""
        self.transition_to(
            target_status=AgentStatus.CANCELLED,
            reason=reason,
            termination_reason=TerminationReason.CANCELLED,
        )
