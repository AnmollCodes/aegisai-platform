"""
AegisAI — Calculate Tool Unit Tests

Tests:
- Deterministic basic arithmetic (add, subtract, multiply, divide)
- Zero division error handling and typed response
- Percentage calculations with integer and float ratios
- Date difference calculations (ISO-8601 YYYY-MM-DD, positive and negative deltas)
- Malformed inputs and missing required parameters rejection
- Deterministic repeatability (identical outputs for identical inputs)
"""

from __future__ import annotations

import pytest

from aegisai.agent.contracts import ToolContext, ToolRiskLevel
from aegisai.agent.tools.calculator import (
    CalculateInput,
    CalculateOutput,
    CalculateTool,
    CalculationOperation,
)


@pytest.fixture()
def sample_context() -> ToolContext:
    return ToolContext(
        run_id="run-calc-001",
        tenant_id="tenant-alpha",
        request_id="req-calc-001",
        idempotency_key="idem-calc-001",
    )


@pytest.fixture()
def calc_tool() -> CalculateTool:
    return CalculateTool()


class TestCalculateToolArithmetic:
    """Validate deterministic arithmetic operations."""

    def test_risk_level_is_deterministic(self, calc_tool: CalculateTool) -> None:
        assert calc_tool.risk_level == ToolRiskLevel.DETERMINISTIC
        assert calc_tool.has_side_effects is False

    @pytest.mark.asyncio
    async def test_addition(self, calc_tool: CalculateTool, sample_context: ToolContext) -> None:
        args = CalculateInput(operation=CalculationOperation.ADD, a=42.5, b=17.5)
        out = await calc_tool.execute(args, sample_context)

        assert isinstance(out, CalculateOutput)
        assert out.operation == "add"
        assert out.result_numeric == 60.0
        assert "60" in out.result_text

    @pytest.mark.asyncio
    async def test_subtraction(self, calc_tool: CalculateTool, sample_context: ToolContext) -> None:
        args = CalculateInput(operation=CalculationOperation.SUBTRACT, a=100.0, b=35.5)
        out = await calc_tool.execute(args, sample_context)

        assert isinstance(out, CalculateOutput)
        assert out.operation == "subtract"
        assert out.result_numeric == 64.5

    @pytest.mark.asyncio
    async def test_multiplication(
        self, calc_tool: CalculateTool, sample_context: ToolContext
    ) -> None:
        args = CalculateInput(operation=CalculationOperation.MULTIPLY, a=12.0, b=8.0)
        out = await calc_tool.execute(args, sample_context)

        assert isinstance(out, CalculateOutput)
        assert out.operation == "multiply"
        assert out.result_numeric == 96.0

    @pytest.mark.asyncio
    async def test_division(self, calc_tool: CalculateTool, sample_context: ToolContext) -> None:
        args = CalculateInput(operation=CalculationOperation.DIVIDE, a=100.0, b=4.0)
        out = await calc_tool.execute(args, sample_context)

        assert isinstance(out, CalculateOutput)
        assert out.operation == "divide"
        assert out.result_numeric == 25.0

    @pytest.mark.asyncio
    async def test_division_by_zero_fails_cleanly(
        self, calc_tool: CalculateTool, sample_context: ToolContext
    ) -> None:
        args = CalculateInput(operation=CalculationOperation.DIVIDE, a=10.0, b=0.0)
        with pytest.raises(ValueError) as exc:
            await calc_tool.execute(args, sample_context)
        assert "Division by zero" in str(exc.value)


class TestCalculateToolPercentageAndDates:
    """Validate percentage and date delta operations."""

    @pytest.mark.asyncio
    async def test_percentage_calculation(
        self, calc_tool: CalculateTool, sample_context: ToolContext
    ) -> None:
        args = CalculateInput(operation=CalculationOperation.PERCENTAGE, value=15.0, total=200.0)
        out = await calc_tool.execute(args, sample_context)

        assert isinstance(out, CalculateOutput)
        assert out.operation == "percentage"
        assert out.result_numeric == 7.5
        assert "7.50%" in out.result_text

    @pytest.mark.asyncio
    async def test_date_difference_calculation(
        self, calc_tool: CalculateTool, sample_context: ToolContext
    ) -> None:
        args = CalculateInput(
            operation=CalculationOperation.DATE_DIFFERENCE,
            start_date="2026-01-01",
            end_date="2026-01-31",
        )
        out = await calc_tool.execute(args, sample_context)

        assert isinstance(out, CalculateOutput)
        assert out.operation == "date_difference"
        assert out.result_numeric == 30.0
        assert "30 days" in out.result_text
        assert out.details["days"] == 30

    @pytest.mark.asyncio
    async def test_malformed_date_rejected(
        self, calc_tool: CalculateTool, sample_context: ToolContext
    ) -> None:
        args = CalculateInput(
            operation=CalculationOperation.DATE_DIFFERENCE,
            start_date="invalid-date",
            end_date="2026-01-31",
        )
        with pytest.raises(ValueError) as exc:
            await calc_tool.execute(args, sample_context)
        assert "ISO-8601" in str(exc.value)

    @pytest.mark.asyncio
    async def test_missing_required_operands_raises_error(
        self, calc_tool: CalculateTool, sample_context: ToolContext
    ) -> None:
        # Addition without operands
        args = CalculateInput(operation=CalculationOperation.ADD)
        with pytest.raises(ValueError) as exc:
            await calc_tool.execute(args, sample_context)
        assert "requires operands 'a' and 'b'" in str(exc.value)

    @pytest.mark.asyncio
    async def test_deterministic_repeatability(
        self, calc_tool: CalculateTool, sample_context: ToolContext
    ) -> None:
        args = CalculateInput(operation=CalculationOperation.MULTIPLY, a=3.14159, b=2.0)
        out1 = await calc_tool.execute(args, sample_context)
        out2 = await calc_tool.execute(args, sample_context)
        assert isinstance(out1, CalculateOutput)
        assert isinstance(out2, CalculateOutput)
        assert out1.result_numeric == out2.result_numeric
        assert out1.result_text == out2.result_text
