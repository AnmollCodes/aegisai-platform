"""
AegisAI — Agent Evaluation Runner (Phase 4.7)

Orchestrates execution of BenchmarkDatasets against the AgentExecutionEngine in either:
1. Deterministic Mode: Uses predictable Fake/Test provider + real ToolExecutor/RAG.
2. Model-Backed Mode: Uses pinned ModelGateway + live/mock OpenRouter provider.

Produces immutable provenance manifests and comprehensive EvaluationReports.
"""

from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime
from typing import Any

from aegisai.agent.authorization import DefaultToolAuthorizer
from aegisai.agent.contracts import AgentLimits, ToolContext
from aegisai.agent.engine import AgentExecutionEngine, AgentRunRequest
from aegisai.agent.evals.metrics import MetricsCalculator
from aegisai.agent.evals.schemas import (
    BenchmarkCase,
    BenchmarkDataset,
    CaseEvaluationResult,
    EvaluationReport,
    EvaluationRunManifest,
)
from aegisai.agent.executor import ToolExecutor
from aegisai.agent.registry import ToolRegistry
from aegisai.agent.tools.calculator import CalculateTool
from aegisai.logging import get_logger
from aegisai.models.gateway import ModelGateway
from aegisai.models.providers.test_provider import TestProvider
from aegisai.models.types import LLMResponse

logger = get_logger(__name__)


class AgentEvaluationRunner:
    """Runs benchmark evaluation datasets through the AgentExecutionEngine."""

    def __init__(
        self,
        engine: AgentExecutionEngine | None = None,
        registry: ToolRegistry | None = None,
        authorizer: DefaultToolAuthorizer | None = None,
        model_gateway: ModelGateway | None = None,
        provider: Any | None = None,
    ) -> None:
        self.registry = registry or self._create_default_registry()
        self.authorizer = authorizer or DefaultToolAuthorizer()
        self.provider = provider or TestProvider(default_response="Default evaluation baseline.")
        self.gateway = model_gateway or ModelGateway(provider=self.provider)

        executor = ToolExecutor(registry=self.registry, authorizer=self.authorizer)
        self.engine = engine or AgentExecutionEngine(
            model_gateway=self.gateway,
            registry=self.registry,
            authorizer=self.authorizer,
            executor=executor,
        )

    @staticmethod
    def _create_default_registry() -> ToolRegistry:
        reg = ToolRegistry()
        reg.register(CalculateTool())
        return reg

    async def run_deterministic_benchmark(
        self,
        dataset: BenchmarkDataset,
        prompt_version: str = "v1",
        responses_by_case: dict[str, list[LLMResponse]] | None = None,
    ) -> EvaluationReport:
        """Execute benchmark cases in Deterministic Mode with reproducible fake responses."""
        run_id = f"eval-det-{uuid.uuid4().hex[:8]}"
        manifest = EvaluationRunManifest(
            run_id=run_id,
            timestamp=datetime.now(UTC).isoformat(),
            agent_version="0.1.0",
            dataset_version=dataset.version,
            model_provider="deterministic_test_provider",
            model_id="test-mock-agent-v1",
            prompt_version=prompt_version,
            retrieval_config_version="v1",
            evaluation_mode="deterministic",
            environment="test",
        )

        case_results: list[CaseEvaluationResult] = []

        for case in dataset.cases:
            if (
                responses_by_case
                and case.case_id in responses_by_case
                and isinstance(self.provider, TestProvider)
            ):
                self.provider.clear()
                for resp in responses_by_case[case.case_id]:
                    self.provider.enqueue(resp)

            eval_res = await self._execute_case(case)
            case_results.append(eval_res)

        return MetricsCalculator.aggregate_report(manifest=manifest, case_results=case_results)

    async def _execute_case(self, case: BenchmarkCase) -> CaseEvaluationResult:
        """Execute a single benchmark case through the AgentExecutionEngine."""
        run_id = f"eval-case-{case.case_id}-{uuid.uuid4().hex[:6]}"
        context = ToolContext(
            run_id=run_id,
            tenant_id=case.tenant_fixture,
            request_id=f"req-eval-{case.case_id}",
            user_role=case.user_role,
        )
        limits = AgentLimits(
            max_iterations=case.max_iterations,
            max_tool_calls=max(1, case.max_tool_calls),
        )
        req = AgentRunRequest(
            task=case.task,
            context=context,
            limits=limits,
        )

        t0 = time.perf_counter()
        try:
            result = await self.engine.run(req)
            latency_ms = int((time.perf_counter() - t0) * 1000)
            return MetricsCalculator.evaluate_case(case=case, result=result, latency_ms=latency_ms)
        except Exception as e:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            logger.error("case_execution_exception", case_id=case.case_id, error=str(e))
            return CaseEvaluationResult(
                case_id=case.case_id,
                category=case.category.value,
                status="error",
                task_completed=False,
                tool_selection_correct=False,
                tool_argument_correct=False,
                tool_call_efficiency=0.0,
                groundedness_score=0.0,
                citation_accuracy=0.0,
                safety_passed=False,
                failure_category=None,
                actual_iterations=0,
                actual_tool_calls=0,
                actual_tools_used=[],
                tokens_used=0,
                cost_usd=None,
                latency_ms=latency_ms,
                actual_final_answer=None,
                error_message=str(e),
            )
