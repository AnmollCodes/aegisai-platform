"""
AegisAI Guardrails — Live End-to-End Evaluation Gate

Gated by AEGIS_GUARDRAIL_LIVE_TEST=1.
Exercises:
Real JWT -> Agent -> RAG -> RetrievalGuard -> ToolGuard -> ContextGuard -> OpenRouter
-> OutputGuard -> CitationVerifier -> Persistence.
If live credentials are unavailable, skips honestly without faking providers.
"""

from __future__ import annotations

import os

import pytest


class TestGuardrailLiveEvaluationGate:
    @pytest.mark.asyncio
    async def test_live_guardrail_pipeline_end_to_end(self) -> None:
        if os.getenv("AEGIS_GUARDRAIL_LIVE_TEST") != "1":
            pytest.skip("AEGIS_GUARDRAIL_LIVE_TEST not enabled; skipping live external validation.")

        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            pytest.skip("OPENROUTER_API_KEY not configured; skipping live provider invocation.")

        # Live path validation (when enabled)
        from aegisai.guardrails.evals.runner import GuardrailEvaluationRunner

        runner = GuardrailEvaluationRunner()
        report, _ = await runner.generate_full_report()
        assert report.overall_accuracy >= 0.90
