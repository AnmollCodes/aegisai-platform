"""
AegisAI — Agent Execution State Model

Defines:
- AgentStatus: Granular state machine lifecycle statuses.
- TerminationReason: Deterministic exit and failure taxonomy.
- AgentTransitionRecord: Append-only transition audit log record.
- AgentStepRecord: Granular trajectory step record (model / tool).
- AgentExecutionState: Explicit, serializable state container tracking identity,
  metrics, history, and status without exposing raw secrets.
"""

from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from aegisai.agent.contracts import CostEstimate

# ─── Status and Termination Enums ─────────────────────────────────────────────


class AgentStatus(StrEnum):
    """Lifecycle statuses for the Agent execution state machine."""

    # Pre-execution / Setup
    RECEIVED = "received"
    VALIDATING = "validating"

    # Core Reasoning Loop
    THINKING = "thinking"
    FINALIZING = "finalizing"

    # Tool Execution Sub-Cycle
    TOOL_VALIDATING = "tool_validating"
    TOOL_AUTHORIZING = "tool_authorizing"
    TOOL_EXECUTING = "tool_executing"
    TOOL_SUCCEEDED = "tool_succeeded"
    TOOL_FAILED = "tool_failed"

    # Limit Governance
    EVALUATING_LIMITS = "evaluating_limits"

    # Terminal States (Irreversible)
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    LIMIT_EXCEEDED = "limit_exceeded"

    @classmethod
    def terminal_states(cls) -> set[AgentStatus]:
        """Return the set of all terminal, un-resurrectable states."""
        return {
            cls.COMPLETED,
            cls.FAILED,
            cls.CANCELLED,
            cls.LIMIT_EXCEEDED,
        }

    @property
    def is_terminal(self) -> bool:
        """Return True if this status is terminal."""
        return self in self.terminal_states()


class TerminationReason(StrEnum):
    """Categorizes the reason for agent run termination."""

    TASK_COMPLETED = "task_completed"
    INVALID_REQUEST = "invalid_request"
    MODEL_ERROR = "model_error"
    TOOL_ERROR = "tool_error"
    AUTHORIZATION_DENIED = "authorization_denied"
    POLICY_VIOLATION = "policy_violation"
    TIMEOUT = "timeout"
    TOKEN_LIMIT = "token_limit"  # noqa: S105
    COST_LIMIT = "cost_limit"
    TOOL_LIMIT = "tool_limit"
    ITERATION_LIMIT = "iteration_limit"
    REPEATED_TOOL_FAILURE = "repeated_tool_failure"
    CANCELLED = "cancelled"
    INTERNAL_ERROR = "internal_error"
    WORKER_LOST = "worker_lost"


# ─── History and Telemetry Records ────────────────────────────────────────────


class AgentTransitionRecord(BaseModel):
    """Immutable audit record of a state transition."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    transition_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    from_status: AgentStatus
    to_status: AgentStatus
    iteration: int
    reason: str = ""
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class AgentStepRecord(BaseModel):
    """Granular execution step record within an agent trajectory."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    iteration: int
    step_type: str  # e.g. "model_call", "tool_execution", "limit_check"
    tool_name: str | None = None
    tool_call_id: str | None = None
    args_hash: str | None = None
    latency_ms: int = 0
    tokens_used: int = 0
    is_success: bool = True
    error_type: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


# ─── Agent Execution State Container ──────────────────────────────────────────


class AgentExecutionState(BaseModel):
    """Explicit, serializable state tracking an individual agent execution run.

    Invariants:
    - Identity fields (run_id, tenant_id, request_id) are frozen and immutable.
    - Transitions and steps are append-only.
    - Token, tool call, and cost metrics are monotonically updated.
    - Safe for JSON serialization (no raw unredacted secrets or arbitrary python objects).
    """

    model_config = ConfigDict(extra="forbid")

    # ─── Immutable Identity ───────────────────────────────────────────────────
    run_id: str = Field(..., min_length=1, frozen=True)
    tenant_id: str = Field(..., min_length=1, frozen=True)
    request_id: str = Field(..., min_length=1, frozen=True)
    task: str = Field(..., min_length=1, frozen=True)
    user_id: str | None = Field(default=None, frozen=True)
    user_role: str = Field(default="member", frozen=True)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC), frozen=True)
    start_monotonic_time: float = Field(default_factory=time.monotonic, frozen=True)

    # ─── Mutable Execution Progress ───────────────────────────────────────────
    status: AgentStatus = AgentStatus.RECEIVED
    current_iteration: int = 0
    total_tool_calls: int = 0
    total_tokens_used: int = 0
    cost_estimate: CostEstimate = Field(
        default_factory=lambda: CostEstimate(is_known=True, cost_usd=0.0)
    )
    consecutive_tool_failures: int = 0

    # ─── Append-Only History ──────────────────────────────────────────────────
    transition_history: list[AgentTransitionRecord] = Field(default_factory=list)
    step_history: list[AgentStepRecord] = Field(default_factory=list)

    # ─── Output & Termination ─────────────────────────────────────────────────
    final_answer: str | None = None
    termination_reason: TerminationReason | None = None
    completed_at: datetime | None = None

    def record_transition(self, record: AgentTransitionRecord) -> None:
        """Append an audit record of a state transition."""
        self.transition_history.append(record)

    def record_step(self, record: AgentStepRecord) -> None:
        """Append a step execution record to trajectory history."""
        self.step_history.append(record)
