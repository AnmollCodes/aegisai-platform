"""
AegisAI — Agent Runtime Subsystem (Phase 4)

Public exports for agent engine, contracts, tool contracts, executor, registry,
authorization, state machine, state models, limits engine, and built-in tools.
"""

from aegisai.agent.authorization import DefaultToolAuthorizer, ToolAuthorizer
from aegisai.agent.contracts import (
    AgentLimits,
    AgentRuntimeError,
    CostEstimate,
    DuplicateToolError,
    InvalidToolContextError,
    InvalidToolSchemaError,
    ToolAuthorizationError,
    ToolContext,
    ToolExecutionError,
    ToolNotFoundError,
    ToolRiskLevel,
    ToolValidationError,
)
from aegisai.agent.engine import (
    AgentExecutionEngine,
    AgentRunRequest,
    AgentRunResult,
)
from aegisai.agent.executor import ToolExecutor
from aegisai.agent.limits import AgentLimitsEngine, LimitCheckResult
from aegisai.agent.prompts import get_system_prompt
from aegisai.agent.registry import ToolRegistry
from aegisai.agent.state import (
    AgentExecutionState,
    AgentStatus,
    AgentStepRecord,
    AgentTransitionRecord,
    TerminationReason,
)
from aegisai.agent.state_machine import (
    AgentStateMachine,
    IllegalStateTransitionError,
    TerminalStateError,
)
from aegisai.agent.tool import Tool, ToolExecutionResult
from aegisai.agent.tools.calculator import (
    CalculateInput,
    CalculateOutput,
    CalculateTool,
    CalculationOperation,
)
from aegisai.agent.tools.rag import (
    EvidenceChunk,
    SearchKnowledgeInput,
    SearchKnowledgeOutput,
    SearchKnowledgeTool,
)

__all__ = [
    "AgentExecutionEngine",
    "AgentExecutionState",
    "AgentLimits",
    "AgentLimitsEngine",
    "AgentRunRequest",
    "AgentRunResult",
    "AgentRuntimeError",
    "AgentStateMachine",
    "AgentStatus",
    "AgentStepRecord",
    "AgentTransitionRecord",
    "CalculateInput",
    "CalculateOutput",
    "CalculateTool",
    "CalculationOperation",
    "CostEstimate",
    "DefaultToolAuthorizer",
    "DuplicateToolError",
    "EvidenceChunk",
    "IllegalStateTransitionError",
    "InvalidToolContextError",
    "InvalidToolSchemaError",
    "LimitCheckResult",
    "SearchKnowledgeInput",
    "SearchKnowledgeOutput",
    "SearchKnowledgeTool",
    "TerminalStateError",
    "TerminationReason",
    "Tool",
    "ToolAuthorizationError",
    "ToolAuthorizer",
    "ToolContext",
    "ToolExecutionError",
    "ToolExecutionResult",
    "ToolExecutor",
    "ToolNotFoundError",
    "ToolRegistry",
    "ToolRiskLevel",
    "ToolValidationError",
    "get_system_prompt",
]
