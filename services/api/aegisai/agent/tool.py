"""
AegisAI — Tool Base Contract and Execution Wrapper

Defines:
- Tool: Abstract base class for all registered agent tools.
- ToolExecutionResult: Structured result container capturing outcome, data, and latency.
- Automatic OpenRouter/OpenAI function-calling schema generation from Pydantic input models.
- Argument parsing from JSON strings or dictionaries.
- Safe execution wrapper with timeout and error isolation.
"""

from __future__ import annotations

import asyncio
import json
import time
from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from aegisai.agent.contracts import (
    ToolContext,
    ToolRiskLevel,
    ToolValidationError,
)
from aegisai.logging import get_logger

logger = get_logger(__name__)


# ─── Tool Execution Result ───────────────────────────────────────────────────


class ToolExecutionResult(BaseModel):
    """Structured result returned by the governed tool execution engine."""

    tool_call_id: str
    tool_name: str
    status: Literal["success", "validation_error", "auth_error", "timeout", "runtime_error"]
    result_data: dict[str, Any] | None = None
    error_message: str | None = None
    latency_ms: int = 0
    is_truncated: bool = False
    original_result_characters: int | None = None
    returned_result_characters: int | None = None


# ─── Tool Base Class ─────────────────────────────────────────────────────────


class Tool(ABC):
    """Abstract contract for all tools registered in the AegisAI Agent Runtime."""

    name: str
    description: str
    version: str = "1.0.0"
    risk_level: ToolRiskLevel = ToolRiskLevel.READ_ONLY
    input_schema: type[BaseModel]
    output_schema: type[BaseModel]
    timeout_seconds: float = 30.0
    has_side_effects: bool = False

    def to_openrouter_tool_definition(self) -> dict[str, Any]:
        """Generate OpenAI/OpenRouter-compatible function tool definition JSON schema."""
        raw_schema = self.input_schema.model_json_schema()
        # Clean title / extra keys for compact representation
        parameters = {
            "type": "object",
            "properties": raw_schema.get("properties", {}),
            "required": raw_schema.get("required", []),
        }
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            },
        }

    def validate_arguments(self, raw_args: BaseModel | dict[str, Any] | str) -> BaseModel:
        """Parse and validate incoming model arguments against the input schema."""
        if isinstance(raw_args, self.input_schema):
            return raw_args

        if isinstance(raw_args, BaseModel):
            parsed_args: dict[str, Any] = raw_args.model_dump()
        elif isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args)
            except Exception as e:
                raise ToolValidationError(
                    tool_name=self.name,
                    details={"error": f"Invalid JSON string: {e}", "raw": raw_args},
                ) from e
        else:
            parsed_args = raw_args

        if not isinstance(parsed_args, dict):
            raise ToolValidationError(
                tool_name=self.name,
                details={
                    "error": "Arguments must be a JSON object / dict",
                    "received": type(parsed_args).__name__,
                },
            )

        try:
            return self.input_schema.model_validate(parsed_args)
        except ValidationError as e:
            raise ToolValidationError(
                tool_name=self.name,
                details={"validation_errors": e.errors(include_url=False)},
            ) from e

    def validate_output(self, raw_output: Any) -> BaseModel:
        """Validate tool execution output against the output schema."""
        if isinstance(raw_output, self.output_schema):
            return raw_output
        return self.output_schema.model_validate(raw_output)

    @abstractmethod
    async def execute(self, arguments: BaseModel, context: ToolContext) -> BaseModel:
        """Execute the core tool logic.

        Must be implemented by concrete tools.
        Arguments are guaranteed to match `self.input_schema`.
        """
        pass

    async def run_safe(
        self,
        tool_call_id: str,
        arguments: BaseModel | dict[str, Any] | str,
        context: ToolContext,
    ) -> ToolExecutionResult:
        """Execute tool with timeout enforcement, error containment, and output schema validation.

        Ensures that unexpected tool crashes do not crash the Agent Runtime.
        """
        t0 = time.perf_counter()

        # 1. Validate Arguments
        if not isinstance(arguments, self.input_schema):
            try:
                validated_args = self.validate_arguments(arguments)
            except ToolValidationError as e:
                latency_ms = int((time.perf_counter() - t0) * 1000)
                logger.warning(
                    "tool_argument_validation_failed",
                    tool_name=self.name,
                    tool_call_id=tool_call_id,
                    tenant_id=context.tenant_id,
                    latency_ms=latency_ms,
                )
                return ToolExecutionResult(
                    tool_call_id=tool_call_id,
                    tool_name=self.name,
                    status="validation_error",
                    error_message=str(e.message),
                    latency_ms=latency_ms,
                )
        else:
            validated_args = arguments

        # 2. Execute with Timeout
        try:
            raw_result = await asyncio.wait_for(
                self.execute(validated_args, context),
                timeout=self.timeout_seconds,
            )
            validated_output = self.validate_output(raw_result)
            latency_ms = int((time.perf_counter() - t0) * 1000)

            logger.info(
                "tool_execution_succeeded",
                tool_name=self.name,
                tool_call_id=tool_call_id,
                tenant_id=context.tenant_id,
                latency_ms=latency_ms,
            )

            return ToolExecutionResult(
                tool_call_id=tool_call_id,
                tool_name=self.name,
                status="success",
                result_data=validated_output.model_dump(),
                latency_ms=latency_ms,
            )
        except TimeoutError:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            logger.error(
                "tool_execution_timeout",
                tool_name=self.name,
                tool_call_id=tool_call_id,
                tenant_id=context.tenant_id,
                timeout_seconds=self.timeout_seconds,
                latency_ms=latency_ms,
            )
            return ToolExecutionResult(
                tool_call_id=tool_call_id,
                tool_name=self.name,
                status="timeout",
                error_message=f"Tool '{self.name}' timed out after {self.timeout_seconds}s.",
                latency_ms=latency_ms,
            )
        except Exception as e:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            logger.error(
                "tool_execution_runtime_error",
                tool_name=self.name,
                tool_call_id=tool_call_id,
                tenant_id=context.tenant_id,
                error=str(e),
                latency_ms=latency_ms,
            )
            return ToolExecutionResult(
                tool_call_id=tool_call_id,
                tool_name=self.name,
                status="runtime_error",
                error_message=f"Tool '{self.name}' failed with error: {e}",
                latency_ms=latency_ms,
            )
