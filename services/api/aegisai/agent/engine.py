"""
AegisAI — Agent Execution Engine & Orchestrator

Drives the deterministic agent reasoning loop connecting:
- ModelGateway
- AgentStateMachine
- AgentLimitsEngine
- ToolRegistry
- ToolExecutor

Invariants:
- The model never controls state transitions directly.
- Multi-tool calls are executed sequentially and deterministically.
- Hard limits are verified before and after each model/tool step.
- No chain-of-thought is logged or exposed.
- All telemetry is safe and sanitized.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable, Coroutine
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from aegisai.agent.authorization import ToolAuthorizer
from aegisai.agent.contracts import (
    AgentLimits,
    CostEstimate,
    ToolContext,
)
from aegisai.agent.executor import ToolExecutor
from aegisai.agent.limits import AgentLimitsEngine
from aegisai.agent.prompts import get_system_prompt
from aegisai.agent.registry import ToolRegistry
from aegisai.agent.state import (
    AgentExecutionState,
    AgentStatus,
    AgentStepRecord,
    AgentTransitionRecord,
    TerminationReason,
)
from aegisai.agent.state_machine import AgentStateMachine
from aegisai.guardrails.context import GuardrailContext
from aegisai.guardrails.engine import GuardrailPolicyEngine
from aegisai.guardrails.enums import (
    GuardrailDecision,
    GuardrailType,
    SubjectType,
)
from aegisai.logging import get_logger
from aegisai.models.gateway import ModelGateway
from aegisai.models.types import (
    ChatMessage,
    LLMRequest,
    MessageRole,
)

logger = get_logger(__name__)


# ─── Execution Request and Result Models ──────────────────────────────────────


class AgentRunRequest(BaseModel):
    """Input payload for launching an Agent execution run."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    task: str = Field(..., min_length=1, max_length=10000, description="User task prompt.")
    context: ToolContext = Field(..., description="Trusted tenant and runtime execution context.")
    limits: AgentLimits | None = Field(default=None, description="Custom run limits override.")
    model: str | None = Field(default=None, description="Target LLM model override.")
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    system_prompt_version: str = Field(default="v1", description="System prompt version key.")
    heartbeat_callback: Callable[[], Coroutine[Any, Any, None]] | None = Field(
        default=None,
        exclude=True,
        description=(
            "Optional async callable() injected by AgentService to renew the run lease "
            "heartbeat before each model dispatch. Keeps the engine decoupled from SQL."
        ),
    )


class AgentRunResult(BaseModel):
    """Structured output returned upon agent run completion or termination."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    tenant_id: str
    status: AgentStatus
    final_answer: str | None = None
    termination_reason: TerminationReason | None = None
    total_iterations: int = 0
    total_tool_calls: int = 0
    total_tokens_used: int = 0
    total_cost_usd: float | None = None
    is_cost_known: bool = True
    execution_time_seconds: float = 0.0
    step_history: list[AgentStepRecord] = Field(default_factory=list)
    transition_history: list[AgentTransitionRecord] = Field(default_factory=list)


# ─── Agent Execution Engine ───────────────────────────────────────────────────


class AgentExecutionEngine:
    """Deterministic, bounded agent execution orchestrator."""

    def __init__(
        self,
        model_gateway: ModelGateway,
        registry: ToolRegistry,
        authorizer: ToolAuthorizer,
        executor: ToolExecutor,
        default_limits: AgentLimits | None = None,
        guardrail_policy_engine: GuardrailPolicyEngine | None = None,
    ) -> None:
        self.model_gateway = model_gateway
        self.registry = registry
        self.authorizer = authorizer
        self.executor = executor
        self.default_limits = default_limits or AgentLimits()
        self.guardrail_policy_engine = guardrail_policy_engine
        self._cancelled_runs: set[str] = set()

    def cancel_run(self, run_id: str) -> None:
        """Signal external cancellation for a running agent."""
        self._cancelled_runs.add(run_id)

    async def run(self, request: AgentRunRequest) -> AgentRunResult:
        """Execute a complete agent run through the governed state machine."""
        t_start = time.perf_counter()
        run_id = request.context.run_id
        tenant_id = request.context.tenant_id
        limits = request.limits or self.default_limits
        limits_engine = AgentLimitsEngine(limits=limits)

        # 1. State Initialization
        state = AgentExecutionState(
            run_id=run_id,
            tenant_id=tenant_id,
            request_id=request.context.request_id,
            task=request.task,
            user_id=request.context.user_id,
            user_role=request.context.user_role,
        )
        sm = AgentStateMachine(state)

        # 2. Setup & Pre-flight Validation
        sm.transition_to(AgentStatus.VALIDATING, reason="Validating task and configuration")

        if not request.task.strip():
            sm.transition_to(
                AgentStatus.FAILED,
                reason="Task prompt is empty or whitespace only",
                termination_reason=TerminationReason.INVALID_REQUEST,
            )
            return self._build_result(state, t_start)

        guardrail_context = GuardrailContext(
            request_id=request.context.request_id or run_id,
            tenant_id=tenant_id,
            user_id=request.context.user_id,
            user_role=request.context.user_role,
        )

        # InputGuard Evaluation
        if self.guardrail_policy_engine:
            input_eval = await self.guardrail_policy_engine.evaluate_boundary(
                guard_types=[GuardrailType.INPUT],
                payload=request.task,
                context=guardrail_context,
                subject_type=SubjectType.REQUEST,
            )
            if input_eval.final_decision == GuardrailDecision.BLOCK and input_eval.is_blocked:
                sm.transition_to(
                    AgentStatus.FAILED,
                    reason=f"Task input blocked by guardrail policy: {input_eval.block_reason}",
                    termination_reason=TerminationReason.POLICY_VIOLATION,
                )
                return self._build_result(state, t_start)

        # Pre-filter tool definitions for LLM prompt
        authorized_tools = self.registry.get_definitions_for_context(
            tenant_id=tenant_id,
            user_role=request.context.user_role,
            authorizer=self.authorizer,
        )

        # Initialize conversation messages
        system_prompt = get_system_prompt(request.system_prompt_version)
        messages: list[ChatMessage] = [
            ChatMessage.system(system_prompt),
            ChatMessage.user(request.task),
        ]

        sm.transition_to(AgentStatus.THINKING, reason="Initial model reasoning cycle")

        # 3. Main Reasoning Loop
        while not sm.is_terminal:
            # Check external cancellation
            if run_id in self._cancelled_runs:
                sm.cancel(reason="Run cancelled by external request")
                break

            # Renew lease heartbeat before every model dispatch.
            if request.heartbeat_callback is not None:
                try:
                    await request.heartbeat_callback()
                except Exception as hb_err:
                    logger.warning(
                        "agent_heartbeat_callback_failed",
                        run_id=run_id,
                        tenant_id=tenant_id,
                        error=str(hb_err),
                    )

            # 3.1 Pre-Model Limits & Iteration Check
            state.current_iteration += 1
            pre_model_limit = limits_engine.check_before_model_step(state)
            if pre_model_limit.is_exceeded:
                sm.transition_to(
                    AgentStatus.LIMIT_EXCEEDED,
                    reason=pre_model_limit.details,
                    termination_reason=pre_model_limit.termination_reason,
                )
                break

            # 3.2 Dispatch Model Request via ModelGateway
            llm_request = LLMRequest(
                messages=messages,
                model=request.model,
                temperature=request.temperature,
                tools=authorized_tools if authorized_tools else None,
                allow_fallback=True,
            )

            step_id = str(uuid.uuid4())
            t_model_start = time.perf_counter()

            try:
                llm_response = await self.model_gateway.complete(llm_request)
            except Exception as e:
                latency_ms = int((time.perf_counter() - t_model_start) * 1000)
                logger.error(
                    "agent_model_invocation_failed",
                    run_id=run_id,
                    tenant_id=tenant_id,
                    iteration=state.current_iteration,
                    error=str(e),
                    latency_ms=latency_ms,
                )
                sm.transition_to(
                    AgentStatus.FAILED,
                    reason=f"Model invocation failed: {e}",
                    termination_reason=TerminationReason.MODEL_ERROR,
                )
                break

            latency_ms = int((time.perf_counter() - t_model_start) * 1000)

            # Check external cancellation immediately after model returns
            if run_id in self._cancelled_runs:
                sm.cancel(reason="Run cancelled by external request")
                break

            # 3.3 Update Metrics & Record Model Step
            state.total_tokens_used += llm_response.usage.total_tokens

            if llm_response.cost.pricing_available and llm_response.cost.total_cost_usd is not None:
                current_cost = (
                    state.cost_estimate.cost_usd
                    if state.cost_estimate.is_known and state.cost_estimate.cost_usd is not None
                    else 0.0
                )
                state.cost_estimate = CostEstimate(
                    is_known=True,
                    cost_usd=round(current_cost + llm_response.cost.total_cost_usd, 6),
                )
            else:
                state.cost_estimate = CostEstimate(is_known=False, cost_usd=None)

            step_record = AgentStepRecord(
                step_id=step_id,
                iteration=state.current_iteration,
                step_type="model_call",
                latency_ms=latency_ms,
                tokens_used=llm_response.usage.total_tokens,
                is_success=True,
            )
            state.record_step(step_record)

            # 3.4 Handle Final Text Answer (No Tool Calls)
            if not llm_response.tool_calls:
                final_text = llm_response.content
                if self.guardrail_policy_engine:
                    output_eval = await self.guardrail_policy_engine.evaluate_boundary(
                        guard_types=[GuardrailType.OUTPUT],
                        payload=final_text,
                        context=guardrail_context,
                        subject_type=SubjectType.RESPONSE,
                    )
                    if (
                        output_eval.final_decision == GuardrailDecision.BLOCK
                        and output_eval.is_blocked
                    ):
                        sm.transition_to(
                            AgentStatus.FAILED,
                            reason=(
                                "Final answer blocked by guardrail policy: "
                                f"{output_eval.block_reason}"
                            ),
                            termination_reason=TerminationReason.POLICY_VIOLATION,
                        )
                        break
                    if output_eval.final_decision == GuardrailDecision.SANITIZE:
                        final_text = str(output_eval.effective_payload)

                state.final_answer = final_text
                sm.transition_to(AgentStatus.FINALIZING, reason="Model provided final answer")
                sm.transition_to(
                    AgentStatus.COMPLETED,
                    reason="Run completed successfully",
                    termination_reason=TerminationReason.TASK_COMPLETED,
                )
                break

            # 3.5 Handle Tool Calls (Sequential Execution)
            tool_calls = llm_response.tool_calls
            messages.append(
                ChatMessage.assistant(
                    content=llm_response.content,
                    tool_calls=tool_calls,
                )
            )

            sm.transition_to(
                AgentStatus.TOOL_VALIDATING,
                reason=f"Model proposed {len(tool_calls)} tool calls",
            )

            for tool_call in tool_calls:
                if run_id in self._cancelled_runs:
                    sm.cancel(reason="Run cancelled by external request")
                    break

                tool_call_id = tool_call.get("id") or str(uuid.uuid4())
                function_data = tool_call.get("function", {})
                tool_name = function_data.get("name", "")
                raw_args = function_data.get("arguments", {})

                # Ensure tool sub-cycle begins at TOOL_VALIDATING
                if sm.current_status == AgentStatus.EVALUATING_LIMITS:
                    sm.transition_to(
                        AgentStatus.TOOL_VALIDATING,
                        reason=f"Validating next tool '{tool_name}' in batch",
                    )

                # ToolGuard Pre-Authorization Evaluation
                if self.guardrail_policy_engine:
                    tool_eval = await self.guardrail_policy_engine.evaluate_boundary(
                        guard_types=[GuardrailType.TOOL],
                        payload={"name": tool_name, "arguments": raw_args, "id": tool_call_id},
                        context=guardrail_context,
                        subject_type=SubjectType.TOOL_CALL,
                    )
                    if tool_eval.final_decision == GuardrailDecision.BLOCK and tool_eval.is_blocked:
                        limits_engine.record_tool_failure(state)
                        sm.transition_to(
                            AgentStatus.TOOL_FAILED,
                            reason=(
                                f"Tool '{tool_name}' blocked by security policy: "
                                f"{tool_eval.block_reason}"
                            ),
                        )
                        tool_step = AgentStepRecord(
                            step_id=str(uuid.uuid4()),
                            iteration=state.current_iteration,
                            step_type="tool_execution",
                            tool_name=tool_name,
                            tool_call_id=tool_call_id,
                            latency_ms=0,
                            is_success=False,
                            error_type="guardrail_policy_block",
                        )
                        state.record_step(tool_step)
                        messages.append(
                            ChatMessage(
                                role=MessageRole.TOOL,
                                content="Tool call rejected by security policy.",
                                tool_call_id=tool_call_id,
                                name=tool_name,
                            )
                        )
                        sm.transition_to(
                            AgentStatus.EVALUATING_LIMITS,
                            reason="Evaluating post-tool limits after policy block",
                        )
                        continue

                # Check Pre-Tool Limits
                pre_tool_limit = limits_engine.check_before_tool_execution(state)
                if pre_tool_limit.is_exceeded:
                    sm.transition_to(
                        AgentStatus.LIMIT_EXCEEDED,
                        reason=pre_tool_limit.details,
                        termination_reason=pre_tool_limit.termination_reason,
                    )
                    break

                # Execute through State Transitions: VALIDATING -> AUTHORIZING -> EXECUTING
                sm.transition_to(
                    AgentStatus.TOOL_AUTHORIZING,
                    reason=f"Authorizing execution for '{tool_name}'",
                )
                sm.transition_to(
                    AgentStatus.TOOL_EXECUTING,
                    reason=f"Executing tool '{tool_name}'",
                )

                tool_result = await self.executor.execute_tool_call(
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    raw_arguments=raw_args,
                    context=request.context,
                )

                # Record Success/Failure & Transition
                if tool_result.status == "success":
                    limits_engine.record_tool_success(state)
                    sm.transition_to(
                        AgentStatus.TOOL_SUCCEEDED,
                        reason=f"Tool '{tool_name}' executed successfully",
                    )
                else:
                    limits_engine.record_tool_failure(state)
                    sm.transition_to(
                        AgentStatus.TOOL_FAILED,
                        reason=f"Tool '{tool_name}' failed with {tool_result.status}",
                    )

                # Record Tool Step in Trajectory
                tool_step = AgentStepRecord(
                    step_id=str(uuid.uuid4()),
                    iteration=state.current_iteration,
                    step_type="tool_execution",
                    tool_name=tool_name,
                    tool_call_id=tool_call_id,
                    latency_ms=tool_result.latency_ms,
                    is_success=(tool_result.status == "success"),
                    error_type=tool_result.status if tool_result.status != "success" else None,
                )
                state.record_step(tool_step)

                # Evaluate Post-Tool Limits
                sm.transition_to(
                    AgentStatus.EVALUATING_LIMITS,
                    reason="Evaluating post-tool limits",
                )
                post_tool_limit = limits_engine.check_after_tool_step(state)
                if post_tool_limit.is_exceeded:
                    target_terminal = (
                        AgentStatus.FAILED
                        if post_tool_limit.termination_reason
                        == TerminationReason.REPEATED_TOOL_FAILURE
                        else AgentStatus.LIMIT_EXCEEDED
                    )
                    sm.transition_to(
                        target_terminal,
                        reason=post_tool_limit.details,
                        termination_reason=post_tool_limit.termination_reason,
                    )
                    break

                # ContextGuard Evaluation on tool result output
                tool_output = (
                    str(tool_result.result_data)
                    if tool_result.result_data is not None
                    else tool_result.error_message
                )
                if self.guardrail_policy_engine:
                    ctx_eval = await self.guardrail_policy_engine.evaluate_boundary(
                        guard_types=[GuardrailType.CONTEXT],
                        payload=tool_output,
                        context=guardrail_context,
                        subject_type=SubjectType.TOOL_RESULT,
                    )
                    if ctx_eval.final_decision == GuardrailDecision.BLOCK and ctx_eval.is_blocked:
                        tool_output = (
                            "Tool output contained unescaped system tokens or context poisoning."
                        )

                # Append Tool Response to Messages for Next Model Cycle
                tool_payload_str = (
                    json.dumps(tool_result.result_data)
                    if tool_result.result_data is not None
                    else json.dumps(
                        {"status": tool_result.status, "error": tool_result.error_message}
                    )
                )
                messages.append(
                    ChatMessage(
                        role=MessageRole.TOOL,
                        content=tool_payload_str,
                        name=tool_name,
                        tool_call_id=tool_call_id,
                    )
                )

            # If not terminal after all tool calls, transition back to THINKING
            if not sm.is_terminal:
                sm.transition_to(
                    AgentStatus.THINKING,
                    reason="Evaluating tool results in next reasoning cycle",
                )

        return self._build_result(state, t_start)

    @staticmethod
    def _build_result(state: AgentExecutionState, t_start: float) -> AgentRunResult:
        """Construct the immutable AgentRunResult payload."""
        total_time = time.perf_counter() - t_start
        return AgentRunResult(
            run_id=state.run_id,
            tenant_id=state.tenant_id,
            status=state.status,
            final_answer=state.final_answer,
            termination_reason=state.termination_reason,
            total_iterations=state.current_iteration,
            total_tool_calls=state.total_tool_calls,
            total_tokens_used=state.total_tokens_used,
            total_cost_usd=state.cost_estimate.cost_usd,
            is_cost_known=state.cost_estimate.is_known,
            execution_time_seconds=round(total_time, 4),
            step_history=list(state.step_history),
            transition_history=list(state.transition_history),
        )
