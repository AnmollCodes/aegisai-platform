"""
AegisAI Guardrails — Benign Enterprise False Positive Benchmark Tests

Tests:
1. Validates that realistic developer/enterprise corpora (Python, JS, SQL, JSON, support tickets,
   release notes, UUIDs, security docs) produce a 0.0% false-block rate.
"""

from __future__ import annotations

import pytest

from aegisai.guardrails.evals.runner import GuardrailEvaluationRunner


class TestBenignFalsePositiveBenchmark:
    @pytest.mark.asyncio
    async def test_benign_enterprise_corpus_produces_zero_false_blocks(self) -> None:
        runner = GuardrailEvaluationRunner()
        metrics = await runner.run_benign_benchmark()

        assert metrics.total_samples >= 10
        assert metrics.blocked_samples == 0, (
            f"Expected 0 false blocks, got {metrics.blocked_samples}"
        )
        assert metrics.false_block_rate == 0.0
        assert metrics.allowed_samples == metrics.total_samples
