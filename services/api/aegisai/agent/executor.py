"""
AegisAI — Tool Execution Engine

Governance boundary between model tool proposals and concrete tool callable execution.

Invariants:
- Centralizes lookup, validation, authorization, timeout, exception isolation, and truncation.
- Tool callables never receive unvalidated arguments or untrusted tenant contexts.
- Sanitizes runtime exceptions and does not leak stack traces or internal secrets.
- Records structured telemetry using SHA-256 argument hashes (no raw payload logging).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from typing import Any

from pydantic import BaseModel, ValidationError

from aegisai.agent.authorization import ToolAuthorizer
from aegisai.agent.contracts import (
    ToolAuthorizationError,
    ToolContext,
    ToolNotFoundError,
    ToolValidationError,
)
from aegisai.agent.limits import AgentLimitsEngine
from aegisai.agent.registry import ToolRegistry
from aegisai.agent.tool import ToolExecutionResult
from aegisai.logging import get_logger

logger = get_logger(__name__)


class ToolExecutor:
    """Governed execution engine for Agent tools."""

    def __init__(
        self,
        registry: ToolRegistry,
        authorizer: ToolAuthorizer,
        limits_engine: AgentLimitsEngine | None = None,
    ) -> None:
        self.registry = registry
        self.authorizer = authorizer
        self.limits_engine = limits_engine

    @staticmethod
    def _compute_args_hash(raw_arguments: dict[str, Any] | str | BaseModel) -> str:
        """Compute a deterministic SHA-256 hash of tool arguments for safe telemetry."""
        try:
            if isinstance(raw_arguments, BaseModel):
                serialized = raw_arguments.model_dump_json()
            elif isinstance(raw_arguments, dict):
                serialized = json.dumps(raw_arguments, sort_keys=True)
            else:
                serialized = str(raw_arguments)
            return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]
        except Exception:
            return "hash_error"

    async def execute_tool_call(
        self,
        tool_call_id: str,
        tool_name: str,
        raw_arguments: dict[str, Any] | str | BaseModel,
        context: ToolContext,
    ) -> ToolExecutionResult:
        """Execute a proposed tool call with full governance checks."""
        t0 = time.perf_counter()
        args_hash = self._compute_args_hash(raw_arguments)

        # 1. Tool Lookup
        tool = self.registry.get(tool_name)
        if tool is None:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            err = ToolNotFoundError(tool_name)
            logger.warning(
                "tool_lookup_failed",
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                tenant_id=context.tenant_id,
                args_hash=args_hash,
                latency_ms=latency_ms,
            )
            return ToolExecutionResult(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                status="validation_error",
                error_message=str(err.message),
                latency_ms=latency_ms,
            )

        # 2. Input Argument Schema Validation
        try:
            validated_args = tool.validate_arguments(raw_arguments)
        except ToolValidationError as e:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            logger.warning(
                "tool_argument_validation_failed",
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                tenant_id=context.tenant_id,
                args_hash=args_hash,
                latency_ms=latency_ms,
            )
            return ToolExecutionResult(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                status="validation_error",
                error_message=str(e.message),
                latency_ms=latency_ms,
            )

        # 3. Execution-Time Authorization Check
        is_authorized = self.authorizer.authorize_execution(
            context=context, tool=tool, arguments=validated_args
        )
        if not is_authorized:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            auth_err = ToolAuthorizationError(
                tool_name=tool_name,
                tenant_id=context.tenant_id,
                reason=f"Role '{context.user_role}' denied execution for risk '{tool.risk_level}'",
            )
            logger.warning(
                "tool_authorization_denied",
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                tenant_id=context.tenant_id,
                user_role=context.user_role,
                risk_level=str(tool.risk_level),
                latency_ms=latency_ms,
            )
            return ToolExecutionResult(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                status="auth_error",
                error_message=str(auth_err.message),
                latency_ms=latency_ms,
            )

        # 4. Execute Callable under Async Timeout
        try:
            raw_output = await asyncio.wait_for(
                tool.execute(validated_args, context),
                timeout=tool.timeout_seconds,
            )
        except TimeoutError:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            logger.error(
                "tool_execution_timeout",
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                tenant_id=context.tenant_id,
                timeout_seconds=tool.timeout_seconds,
                latency_ms=latency_ms,
            )
            return ToolExecutionResult(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                status="timeout",
                error_message=f"Tool '{tool_name}' timed out after {tool.timeout_seconds}s.",
                latency_ms=latency_ms,
            )
        except Exception as e:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            logger.error(
                "tool_execution_runtime_exception",
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                tenant_id=context.tenant_id,
                error=str(e),
                latency_ms=latency_ms,
            )
            # Exception containment: sanitize error message to avoid credential leaks
            return ToolExecutionResult(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                status="runtime_error",
                error_message=f"Internal error executing tool '{tool_name}'.",
                latency_ms=latency_ms,
            )

        # 5. Output Schema Validation
        try:
            validated_output = tool.validate_output(raw_output)
            result_dict = validated_output.model_dump()
        except ValidationError as e:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            logger.error(
                "tool_output_validation_failed",
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                tenant_id=context.tenant_id,
                validation_errors=e.errors(include_url=False),
                latency_ms=latency_ms,
            )
            return ToolExecutionResult(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                status="runtime_error",
                error_message=f"Tool '{tool_name}' failed output schema validation.",
                latency_ms=latency_ms,
            )

        # 6. Result Size Truncation Check
        latency_ms = int((time.perf_counter() - t0) * 1000)
        is_truncated = False
        orig_chars = None
        ret_chars = None

        if self.limits_engine is not None:
            serialized_json = json.dumps(result_dict)
            _, meta = self.limits_engine.sanitize_and_truncate_tool_result(serialized_json)
            if meta["is_truncated"]:
                is_truncated = True
                orig_chars = meta["original_chars"]
                ret_chars = meta["truncated_chars"]

        logger.info(
            "tool_execution_completed",
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            tenant_id=context.tenant_id,
            args_hash=args_hash,
            is_truncated=is_truncated,
            latency_ms=latency_ms,
        )

        return ToolExecutionResult(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            status="success",
            result_data=result_dict,
            is_truncated=is_truncated,
            original_result_characters=orig_chars,
            returned_result_characters=ret_chars,
            latency_ms=latency_ms,
        )
