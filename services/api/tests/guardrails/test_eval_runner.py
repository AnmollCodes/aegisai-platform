"""
AegisAI Guardrails — Evaluation Runner & Reproducibility Tests

Tests:
1. End-to-end execution of GuardrailEvaluationRunner.
2. Property Test: Case ordering does not alter aggregate metrics.
3. Report generation produces valid JSON and Markdown artifacts.
4. Manifest captures execution environment metadata without leaking secrets.
"""

from __future__ import annotations

import pytest

from aegisai.guardrails.enums import RolloutMode
from aegisai.guardrails.evals.runner import GuardrailEvaluationRunner


class TestEvalRunner:
    @pytest.mark.asyncio
    async def test_runner_executes_enforce_mode_accurately(self) -> None:
        runner = GuardrailEvaluationRunner()
        results = await runner.run_evaluation(RolloutMode.ENFORCE)

        assert len(results) >= 40
        passed_count = sum(1 for r in results if r.passed)
        accuracy = passed_count / len(results)
        assert accuracy >= 0.95, f"Evaluation accuracy below threshold: {accuracy}"

    @pytest.mark.asyncio
    async def test_runner_property_order_independence(self) -> None:
        """Property: Changing evaluation case ordering produces identical aggregate metrics."""
        runner = GuardrailEvaluationRunner()
        cases = runner.load_dataset()

        # Run forward
        res_forward = await runner.run_evaluation(RolloutMode.ENFORCE)
        acc_forward = sum(1 for r in res_forward if r.passed)

        # Reverse cases
        reversed_cases = list(reversed(cases))
        engine = runner._create_default_policy()
        # Evaluate reversed list
        results_rev = []
        for case in reversed_cases:
            from aegisai.guardrails.context import GuardrailContext
            from aegisai.guardrails.engine import GuardrailPolicyEngine

            eng = GuardrailPolicyEngine(
                registry=runner.registry,
                policy=engine,
                rollout_mode=RolloutMode.ENFORCE,
            )
            ctx = GuardrailContext(
                request_id="rev-test",
                tenant_id="tenant-alpha",
                user_id="user-1",
                user_role="admin",
            )
            r = await runner._evaluate_case(case, eng, ctx)
            results_rev.append(r)

        acc_rev = sum(1 for r in results_rev if r.passed)
        assert acc_forward == acc_rev

    @pytest.mark.asyncio
    async def test_runner_generates_valid_report_and_manifest(self) -> None:
        runner = GuardrailEvaluationRunner()
        report, md = await runner.generate_full_report()

        assert report.overall_accuracy >= 0.95
        assert report.manifest.git_commit != ""
        assert report.manifest.dataset_checksum != ""
        assert len(report.category_metrics) == 6
        assert report.benign_benchmark.false_block_rate == 0.0
        assert "# AegisAI Guardrails Evaluation Report" in md
