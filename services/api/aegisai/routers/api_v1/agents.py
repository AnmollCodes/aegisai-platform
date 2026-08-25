"""
AegisAI — Agent API Router (Beta Closure)

Endpoints:
- POST /api/v1/agents/runs                     — Launch synchronous bounded agent run
- GET  /api/v1/agents/runs/{run_id}            — Fetch persistent agent run status & metrics
- GET  /api/v1/agents/runs/{run_id}/steps      — Fetch sanitized agent step trajectory & tool audits
- POST /api/v1/agents/runs/{run_id}/cancel     — Cancel an active agent run (idempotent)
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field

from aegisai.agent.contracts import AgentLimits, ToolContext
from aegisai.agent.engine import AgentRunRequest, AgentRunResult
from aegisai.agent.service import AgentRunDTO, AgentService, AgentStepDTO
from aegisai.logging import get_logger
from aegisai.routers.api_v1.context import get_tool_context

logger = get_logger(__name__)

router = APIRouter(prefix="/agents", tags=["agents"])


# ─── Request & Response Schemas ───────────────────────────────────────────────


class AgentLimitsOverride(BaseModel):
    """Optional limits overrides provided by client."""

    model_config = ConfigDict(extra="forbid")

    max_iterations: int | None = Field(default=None, ge=1, le=50)
    max_tool_calls: int | None = Field(default=None, ge=0, le=100)
    max_total_tokens: int | None = Field(default=None, ge=100)
    max_execution_time_seconds: float | None = Field(default=None, ge=1.0, le=300.0)


class LaunchAgentRunRequest(BaseModel):
    """Input payload to launch an agent execution."""

    model_config = ConfigDict(extra="forbid")

    task: str = Field(..., min_length=1, max_length=10000, description="Task prompt for the agent.")
    model: str | None = Field(default=None, description="Optional LLM model override.")
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    limits: AgentLimitsOverride | None = Field(
        default=None, description="Optional limit overrides."
    )


class AgentRunResponse(BaseModel):
    """Synchronous execution result payload."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    tenant_id: str
    request_id: str
    status: str
    termination_reason: str | None = None
    final_answer: str | None = None
    total_iterations: int = 0
    total_tool_calls: int = 0
    total_tokens_used: int = 0
    total_cost_usd: float | None = None
    is_cost_known: bool = True
    execution_time_seconds: float = 0.0


class AgentRunStatusResponse(BaseModel):
    """Persistent agent run metadata and status response."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    tenant_id: str
    request_id: str
    task: str
    status: str
    termination_reason: str | None = None
    final_answer: str | None = None
    total_iterations: int
    total_tool_calls: int
    total_tokens: int
    total_cost_usd: float | None = None
    cost_known: bool = True
    execution_time_ms: int | None = None
    idempotency_key: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None


class CancelRunResponse(BaseModel):
    """Response for a cancel request."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    tenant_id: str
    cancelled: bool
    message: str


class AgentStepAuditResponse(BaseModel):
    """Sanitized step audit log record."""

    model_config = ConfigDict(extra="forbid")

    step_id: str
    sequence_number: int
    iteration: int
    step_type: str
    tool_name: str | None = None
    status: str | None = None
    latency_ms: int | None = None
    error_type: str | None = None
    args_hash: str | None = None
    result_truncated: bool | None = None
    tokens_used: int | None = None
    created_at: datetime


# ─── Service Dependency ───────────────────────────────────────────────────────


def get_agent_service(request: Request) -> AgentService:
    """FastAPI dependency to retrieve the application-configured AgentService."""
    service: AgentService | None = getattr(request.app.state, "agent_service", None)
    if service is None:
        logger.error("agent_service_not_initialized_on_app_state")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent service is not initialized or unavailable.",
        )
    return service


# ─── Endpoints ────────────────────────────────────────────────────────────────


@router.post(
    "/runs",
    response_model=AgentRunResponse,
    status_code=status.HTTP_200_OK,
    summary="Execute an agent task",
    description=(
        "Launches a synchronous, bounded agent reasoning run with tool governance "
        "and persistent audit logging."
    ),
)
async def launch_agent_run(
    request: LaunchAgentRunRequest,
    context: Annotated[ToolContext, Depends(get_tool_context)],
    service: Annotated[AgentService, Depends(get_agent_service)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> AgentRunResponse:
    """Execute a synchronous agent run under trusted tenant context."""
    # Convert limits override if provided
    limits_override = None
    if request.limits:
        limits_override = AgentLimits(
            max_iterations=request.limits.max_iterations or 10,
            max_tool_calls=request.limits.max_tool_calls or 25,
            max_tokens_total=request.limits.max_total_tokens or 100000,
            max_execution_time_seconds=request.limits.max_execution_time_seconds or 60.0,
        )

    run_request = AgentRunRequest(
        task=request.task,
        context=context,
        limits=limits_override,
        model=request.model,
        temperature=request.temperature,
    )

    result: AgentRunResult = await service.execute_run(
        run_request,
        idempotency_key=idempotency_key,
    )

    return AgentRunResponse(
        run_id=result.run_id,
        tenant_id=result.tenant_id,
        request_id=context.request_id,
        status=str(result.status),
        termination_reason=str(result.termination_reason) if result.termination_reason else None,
        final_answer=result.final_answer,
        total_iterations=result.total_iterations,
        total_tool_calls=result.total_tool_calls,
        total_tokens_used=result.total_tokens_used,
        total_cost_usd=result.total_cost_usd,
        is_cost_known=result.is_cost_known,
        execution_time_seconds=result.execution_time_seconds,
    )


@router.get(
    "/runs/{run_id}",
    response_model=AgentRunStatusResponse,
    summary="Get agent run status",
    description="Fetches persistent metadata, metrics, and terminal status for a specific run.",
)
async def get_agent_run(
    run_id: str,
    context: Annotated[ToolContext, Depends(get_tool_context)],
    service: Annotated[AgentService, Depends(get_agent_service)],
) -> AgentRunStatusResponse:
    """Fetch persistent run state verifying tenant isolation."""
    run: AgentRunDTO = await service.get_run(tenant_id=context.tenant_id, run_id=run_id)
    return AgentRunStatusResponse(
        run_id=run.run_id,
        tenant_id=run.tenant_id,
        request_id=run.request_id,
        task=run.task,
        status=run.status,
        termination_reason=run.termination_reason,
        final_answer=run.final_answer,
        total_iterations=run.total_iterations,
        total_tool_calls=run.total_tool_calls,
        total_tokens=run.total_tokens,
        total_cost_usd=run.total_cost_usd,
        cost_known=run.cost_known,
        execution_time_ms=run.execution_time_ms,
        idempotency_key=run.idempotency_key,
        created_at=run.created_at,
        started_at=run.started_at,
        completed_at=run.completed_at,
    )


@router.get(
    "/runs/{run_id}/steps",
    response_model=list[AgentStepAuditResponse],
    summary="Get agent run step history",
    description="Fetches sanitized trajectory steps and tool audits under tenant isolation.",
)
async def get_agent_run_steps(
    run_id: str,
    context: Annotated[ToolContext, Depends(get_tool_context)],
    service: Annotated[AgentService, Depends(get_agent_service)],
) -> list[AgentStepAuditResponse]:
    """Fetch sanitized step trajectory under tenant isolation."""
    steps: list[AgentStepDTO] = await service.get_run_steps(
        tenant_id=context.tenant_id, run_id=run_id
    )
    return [
        AgentStepAuditResponse(
            step_id=s.step_id,
            sequence_number=s.sequence_number,
            iteration=s.iteration,
            step_type=s.step_type,
            tool_name=s.tool_name,
            status=s.status,
            latency_ms=s.latency_ms,
            error_type=s.error_type,
            args_hash=s.args_hash,
            result_truncated=s.result_truncated,
            tokens_used=s.tokens_used,
            created_at=s.created_at,
        )
        for s in steps
    ]


@router.post(
    "/runs/{run_id}/cancel",
    response_model=CancelRunResponse,
    status_code=status.HTTP_200_OK,
    summary="Cancel an active agent run",
    description=(
        "Signals cancellation for an active agent run. "
        "Idempotent: cancelling an already-terminated run returns "
        "the current status without error. "
        "Strictly tenant-scoped — cannot cancel another tenant's run."
    ),
)
async def cancel_agent_run(
    run_id: str,
    context: Annotated[ToolContext, Depends(get_tool_context)],
    service: Annotated[AgentService, Depends(get_agent_service)],
) -> CancelRunResponse:
    """Cancel an active agent run under tenant isolation."""
    # Verify the run exists and belongs to this tenant before cancelling
    try:
        run: AgentRunDTO = await service.get_run(tenant_id=context.tenant_id, run_id=run_id)
    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Agent run '{run_id}' not found for this tenant.",
        ) from err

    # If the run is already in a terminal state, return idempotent success
    terminal_statuses = {"completed", "failed", "cancelled", "limit_exceeded"}
    if run.status in terminal_statuses:
        logger.info(
            "agent_cancel_noop_terminal_run",
            run_id=run_id,
            tenant_id=context.tenant_id,
            current_status=run.status,
        )
        return CancelRunResponse(
            run_id=run_id,
            tenant_id=context.tenant_id,
            cancelled=run.status == "cancelled",
            message=f"Run is already in terminal state '{run.status}'. No action taken.",
        )

    # Signal cancellation to the engine (in-process signal)
    service.engine.cancel_run(run_id)

    logger.info(
        "agent_cancel_signal_sent",
        run_id=run_id,
        tenant_id=context.tenant_id,
        user_id=context.user_id,
    )

    return CancelRunResponse(
        run_id=run_id,
        tenant_id=context.tenant_id,
        cancelled=True,
        message="Cancellation signal sent. Run will stop at the next cancellation checkpoint.",
    )
