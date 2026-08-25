"""
AegisAI — Calculate Tool

Provides deterministic arithmetic, percentage, and date difference calculations.

Invariants:
- 100% deterministic, zero LLM, zero network, zero database.
- Strictly prohibited: eval(), exec(), subprocess, shell execution.
- Typed inputs and outputs with strict validation.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from aegisai.agent.contracts import ToolContext, ToolRiskLevel
from aegisai.agent.tool import Tool


class CalculationOperation(StrEnum):
    """Supported deterministic operations."""

    ADD = "add"
    SUBTRACT = "subtract"
    MULTIPLY = "multiply"
    DIVIDE = "divide"
    PERCENTAGE = "percentage"
    DATE_DIFFERENCE = "date_difference"


class CalculateInput(BaseModel):
    """Input parameters for the CalculateTool."""

    model_config = ConfigDict(extra="forbid")

    operation: CalculationOperation = Field(
        ...,
        description=(
            "The mathematical or calendar operation to execute: "
            "'add', 'subtract', 'multiply', 'divide', 'percentage', or 'date_difference'."
        ),
    )
    a: float | None = Field(
        default=None, description="First numeric operand for arithmetic operations."
    )
    b: float | None = Field(
        default=None, description="Second numeric operand for arithmetic operations."
    )
    value: float | None = Field(
        default=None, description="Numerator / part value for percentage calculation."
    )
    total: float | None = Field(
        default=None, description="Denominator / total base for percentage calculation."
    )
    start_date: str | None = Field(
        default=None, description="Start date in ISO-8601 format (YYYY-MM-DD)."
    )
    end_date: str | None = Field(
        default=None, description="End date in ISO-8601 format (YYYY-MM-DD)."
    )


class CalculateOutput(BaseModel):
    """Structured calculation result."""

    model_config = ConfigDict(extra="forbid")

    operation: str
    result_numeric: float | None = None
    result_text: str
    details: dict[str, Any] = Field(default_factory=dict)


class CalculateTool(Tool):
    """Deterministic calculation tool for arithmetic, percentages, and calendar math."""

    name = "calculate"
    description = (
        "Perform exact deterministic mathematical calculations (add, subtract, "
        "multiply, divide, percentage) or compute date differences in days."
    )
    version = "1.0.0"
    risk_level = ToolRiskLevel.DETERMINISTIC
    input_schema = CalculateInput
    output_schema = CalculateOutput
    timeout_seconds = 5.0
    has_side_effects = False

    async def execute(self, arguments: BaseModel, context: ToolContext) -> BaseModel:
        args = CalculateInput.model_validate(arguments)

        if args.operation == CalculationOperation.ADD:
            if args.a is None or args.b is None:
                raise ValueError("Operation 'add' requires operands 'a' and 'b'.")
            res = args.a + args.b
            return CalculateOutput(
                operation=args.operation.value,
                result_numeric=res,
                result_text=f"{args.a} + {args.b} = {res}",
            )

        if args.operation == CalculationOperation.SUBTRACT:
            if args.a is None or args.b is None:
                raise ValueError("Operation 'subtract' requires operands 'a' and 'b'.")
            res = args.a - args.b
            return CalculateOutput(
                operation=args.operation.value,
                result_numeric=res,
                result_text=f"{args.a} - {args.b} = {res}",
            )

        if args.operation == CalculationOperation.MULTIPLY:
            if args.a is None or args.b is None:
                raise ValueError("Operation 'multiply' requires operands 'a' and 'b'.")
            res = args.a * args.b
            return CalculateOutput(
                operation=args.operation.value,
                result_numeric=res,
                result_text=f"{args.a} * {args.b} = {res}",
            )

        if args.operation == CalculationOperation.DIVIDE:
            if args.a is None or args.b is None:
                raise ValueError("Operation 'divide' requires operands 'a' and 'b'.")
            if args.b == 0.0:
                raise ValueError("Division by zero is undefined.")
            res = args.a / args.b
            return CalculateOutput(
                operation=args.operation.value,
                result_numeric=res,
                result_text=f"{args.a} / {args.b} = {res}",
            )

        if args.operation == CalculationOperation.PERCENTAGE:
            if args.value is None or args.total is None:
                raise ValueError("Operation 'percentage' requires operands 'value' and 'total'.")
            if args.total == 0.0:
                raise ValueError("Percentage calculation with total=0 is undefined.")
            pct = (args.value / args.total) * 100.0
            return CalculateOutput(
                operation=args.operation.value,
                result_numeric=pct,
                result_text=f"({args.value} / {args.total}) * 100 = {pct:.2f}%",
                details={"percentage": pct, "value": args.value, "total": args.total},
            )

        if args.operation == CalculationOperation.DATE_DIFFERENCE:
            if not args.start_date or not args.end_date:
                raise ValueError(
                    "Operation 'date_difference' requires 'start_date' and 'end_date'."
                )
            try:
                d_start = date.fromisoformat(args.start_date)
                d_end = date.fromisoformat(args.end_date)
            except ValueError as e:
                raise ValueError(f"Dates must be in valid ISO-8601 format (YYYY-MM-DD): {e}") from e

            days = (d_end - d_start).days
            return CalculateOutput(
                operation=args.operation.value,
                result_numeric=float(days),
                result_text=f"{days} days between {args.start_date} and {args.end_date}",
                details={"start_date": args.start_date, "end_date": args.end_date, "days": days},
            )

        raise ValueError(f"Unsupported calculation operation: '{args.operation}'")
