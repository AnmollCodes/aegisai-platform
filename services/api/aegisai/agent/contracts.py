"""
AegisAI — Agent Contracts and Core Interfaces

Defines:
- ToolRiskLevel: Typed risk taxonomy (READ_ONLY, DETERMINISTIC, LOW_RISK_READ, etc.).
- ToolContext: Immutable runtime context (run_id, tenant_id, request_id, etc.).
- AgentLimits: Typed limits configuration with range validation and Settings factory.
- CostEstimate: Structured cost model ensuring unknown cost is never faked as free.
- Typed exception hierarchy for the Agent subsystem.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from aegisai.config import Settings
from aegisai.errors import AegisAIError, ErrorCode

# ─── Risk Taxonomy ────────────────────────────────────────────────────────────


class ToolRiskLevel(StrEnum):
    """Categorizes the risk profile and mutation potential of a registered tool."""

    READ_ONLY = "read_only"
    DETERMINISTIC = "deterministic"
    LOW_RISK_READ = "low_risk_read"
    HIGH_RISK_MUTATION = "high_risk_mutation"
    IRREVERSIBLE = "irreversible"
    PENDING_APPROVAL = "pending_approval"


# ─── Tool Context ─────────────────────────────────────────────────────────────


class ToolContext(BaseModel):
    """Immutable execution context injected by the Agent Runtime.

    The model MUST NEVER be allowed to supply or override tenant_id.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str = Field(..., min_length=1, description="Unique agent execution run identifier")
    tenant_id: str = Field(..., min_length=1, description="Tenant partition identifier")
    request_id: str = Field(..., min_length=1, description="HTTP request trace identifier")
    idempotency_key: str | None = Field(
        default=None, description="Idempotency key for operation deduplication"
    )
    user_id: str | None = Field(default=None, description="Authenticated user identifier")
    user_role: str = Field(
        default="member", description="User authorization role (e.g. member, admin)"
    )


# ─── Agent Limits Configuration ───────────────────────────────────────────────


class AgentLimits(BaseModel):
    """Execution boundaries and limits enforced by the Agent Runtime."""

    model_config = ConfigDict(extra="forbid")

    max_iterations: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Maximum reasoning iterations allowed per agent run",
    )
    max_tool_calls: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Maximum cumulative tool calls permitted per agent run",
    )
    max_execution_time_seconds: float = Field(
        default=30.0,
        ge=1.0,
        le=300.0,
        description="Maximum wall-clock timeout in seconds for the entire run",
    )
    max_tokens_total: int = Field(
        default=10_000,
        ge=100,
        le=1_000_000,
        description="Maximum total cumulative prompt and completion tokens per run",
    )
    max_cost_usd: float = Field(
        default=0.50,
        ge=0.0,
        le=100.0,
        description="Maximum cost budget ceiling in USD per agent run",
    )
    max_tool_result_characters: int = Field(
        default=20_000,
        ge=100,
        le=500_000,
        description="Maximum character length for individual tool results before truncation",
    )
    max_consecutive_tool_failures: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum consecutive tool errors before aborting the run",
    )

    @classmethod
    def from_settings(cls, settings: Settings) -> AgentLimits:
        """Construct AgentLimits from application Settings."""
        return cls(
            max_iterations=settings.agent_max_iterations,
            max_tool_calls=settings.agent_max_tool_calls,
            max_execution_time_seconds=settings.agent_max_execution_time_seconds,
            max_tokens_total=settings.agent_max_tokens_total,
            max_cost_usd=settings.agent_max_cost_usd,
            max_tool_result_characters=settings.agent_max_tool_result_characters,
            max_consecutive_tool_failures=settings.agent_max_consecutive_tool_failures,
        )


# ─── Cost Estimation Model ────────────────────────────────────────────────────


class CostEstimate(BaseModel):
    """Structured cost tracking model.

    Crucial invariant: If cost cannot be calculated, is_known=False and cost_usd=None.
    Unknown cost is NEVER faked as $0.00.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    is_known: bool
    cost_usd: float | None = None

    def is_within_budget(self, budget_limit_usd: float) -> bool:
        """Return True if cost is known and within budget, or False if cost exceeds budget."""
        if not self.is_known or self.cost_usd is None:
            return True
        return self.cost_usd <= budget_limit_usd

    def is_budget_exceeded(self, budget_limit_usd: float) -> bool:
        """Return True only if cost is known and strictly exceeds the budget ceiling."""
        if not self.is_known or self.cost_usd is None:
            return False
        return self.cost_usd > budget_limit_usd


# ─── Typed Exception Hierarchy ────────────────────────────────────────────────


class AgentRuntimeError(AegisAIError):
    """Base error for all agent runtime failures."""

    code: str = ErrorCode.INTERNAL_ERROR
    status_code: int = 500

    def __init__(
        self,
        message: str | None = None,
        *,
        details: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message=message, details=details, cause=cause)


class ToolNotFoundError(AgentRuntimeError):
    """Raised when an agent attempts to invoke an unregistered tool."""

    code: str = ErrorCode.NOT_FOUND
    status_code: int = 404

    def __init__(self, tool_name: str) -> None:
        super().__init__(
            message=f"Tool '{tool_name}' is not registered in the ToolRegistry.",
            details={"tool_name": tool_name},
        )


class DuplicateToolError(AgentRuntimeError):
    """Raised when registering a tool with a name that already exists."""

    code: str = ErrorCode.CONFLICT
    status_code: int = 409

    def __init__(self, tool_name: str) -> None:
        super().__init__(
            message=f"Tool '{tool_name}' is already registered.",
            details={"tool_name": tool_name},
        )


class InvalidToolSchemaError(AgentRuntimeError):
    """Raised when a tool schema is invalid or cannot be converted."""

    code: str = ErrorCode.CONFIGURATION_ERROR
    status_code: int = 500

    def __init__(self, tool_name: str, reason: str) -> None:
        super().__init__(
            message=f"Tool '{tool_name}' has an invalid schema: {reason}",
            details={"tool_name": tool_name, "reason": reason},
        )


class ToolValidationError(AgentRuntimeError):
    """Raised when model-supplied tool arguments fail schema validation."""

    code: str = ErrorCode.VALIDATION_ERROR
    status_code: int = 422

    def __init__(self, tool_name: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message=f"Arguments for tool '{tool_name}' failed schema validation.",
            details=details or {"tool_name": tool_name},
        )


class ToolAuthorizationError(AgentRuntimeError):
    """Raised when a tenant or user is unauthorized to execute a tool."""

    code: str = ErrorCode.FORBIDDEN
    status_code: int = 403

    def __init__(self, tool_name: str, tenant_id: str, reason: str = "Access denied") -> None:
        super().__init__(
            message=(
                f"Unauthorized to execute tool '{tool_name}' for tenant '{tenant_id}': {reason}"
            ),
            details={"tool_name": tool_name, "tenant_id": tenant_id, "reason": reason},
        )


class InvalidToolContextError(AgentRuntimeError):
    """Raised when runtime context is malformed or missing required scoping fields."""

    code: str = ErrorCode.BAD_REQUEST
    status_code: int = 400

    def __init__(self, reason: str) -> None:
        super().__init__(
            message=f"Invalid tool execution context: {reason}",
            details={"reason": reason},
        )


class ToolExecutionError(AgentRuntimeError):
    """Raised when an error occurs during tool execution."""

    code: str = ErrorCode.TOOL_ERROR
    status_code: int = 500

    def __init__(self, tool_name: str, reason: str) -> None:
        super().__init__(
            message=f"Execution of tool '{tool_name}' failed: {reason}",
            details={"tool_name": tool_name, "reason": reason},
        )
