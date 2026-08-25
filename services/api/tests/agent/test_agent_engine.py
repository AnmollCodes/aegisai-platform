"""
AegisAI — Agent Execution Engine & Reasoning Loop Unit and Integration Tests

Tests:
1. Direct final answer (1 iteration, COMPLETED)
2. Single tool execution (search_knowledge -> final answer, 2 iterations, 1 tool call)
3. Arithmetic tool execution (calculate -> final answer)
4. Invalid tool call handling and model recovery
5. Unauthorized tool call rejection
6. Tool timeout handling and limits evaluation
7. Repeated tool failures trigger REPEATED_TOOL_FAILURE
8. Upstream model provider error handling (FAILED, MODEL_ERROR)
9. Max iterations exceeded (LIMIT_EXCEEDED, ITERATION_LIMIT)
10. Max tool calls exceeded (LIMIT_EXCEEDED, TOOL_LIMIT)
11. External run cancellation
12. Multi-tool sequential execution in deterministic order
13. Concurrency isolation across simultaneous agent engine runs
14. Real RAG tool integration (with PostgreSQL + pgvector)
15. Optional live model smoke test (gated by AEGIS_AGENT_LIVE_TEST=1)
"""

from __future__ import annotations

import asyncio
import os
import uuid
from unittest.mock import AsyncMock

import pytest

from aegisai.agent.authorization import DefaultToolAuthorizer
from aegisai.agent.contracts import AgentLimits, ToolContext
from aegisai.agent.engine import AgentExecutionEngine, AgentRunRequest, AgentRunResult
from aegisai.agent.executor import ToolExecutor
from aegisai.agent.registry import ToolRegistry
from aegisai.agent.state import AgentStatus, TerminationReason
from aegisai.agent.tools.calculator import CalculateTool
from aegisai.agent.tools.rag import SearchKnowledgeTool
from aegisai.models.gateway import ModelGateway
from aegisai.models.providers.test_provider import TestProvider
from aegisai.models.types import (
    FinishReason,
    LLMResponse,
    UsageMetadata,
)
from aegisai.rag.pipeline import RAGPipeline
from aegisai.rag.types import ScoredChunk


@pytest.fixture()
def sample_context() -> ToolContext:
    return ToolContext(
        run_id="run-orch-001",
        tenant_id="tenant-alpha",
        request_id="req-orch-001",
        idempotency_key="idem-orch-001",
        user_role="member",
    )


@pytest.fixture()
def mock_rag_pipeline() -> AsyncMock:
    pipeline = AsyncMock(spec=RAGPipeline)
    pipeline.retrieve.return_value = [
        ScoredChunk(
            chunk_id="c1",
            document_id="doc-1",
            document_title="Security Policy",
            chunk_index=0,
            content="AES-256-GCM is mandatory for all customer data storage.",
            final_score=0.92,
        )
    ]
    return pipeline


@pytest.fixture()
def tool_registry(mock_rag_pipeline: AsyncMock) -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(SearchKnowledgeTool(rag_pipeline=mock_rag_pipeline))
    reg.register(CalculateTool())
    return reg


@pytest.fixture()
def authorizer() -> DefaultToolAuthorizer:
    return DefaultToolAuthorizer()


@pytest.fixture()
def tool_executor(tool_registry: ToolRegistry, authorizer: DefaultToolAuthorizer) -> ToolExecutor:
    return ToolExecutor(registry=tool_registry, authorizer=authorizer)


# ─── Test Suite: Deterministic Fake Model Scenarios ──────────────────────────


class TestAgentExecutionEngineDeterministicScenarios:
    """Validate all core deterministic agent orchestrator scenarios."""

    @pytest.mark.asyncio
    async def test_scenario_1_direct_final_answer(
        self,
        tool_registry: ToolRegistry,
        authorizer: DefaultToolAuthorizer,
        tool_executor: ToolExecutor,
        sample_context: ToolContext,
    ) -> None:
        provider = TestProvider(default_response="The capital of France is Paris.")
        gateway = ModelGateway(provider=provider)
        engine = AgentExecutionEngine(
            model_gateway=gateway,
            registry=tool_registry,
            authorizer=authorizer,
            executor=tool_executor,
        )

        req = AgentRunRequest(task="What is the capital of France?", context=sample_context)
        res = await engine.run(req)

        assert res.status == AgentStatus.COMPLETED
        assert res.termination_reason == TerminationReason.TASK_COMPLETED
        assert res.total_iterations == 1
        assert res.total_tool_calls == 0
        assert res.final_answer == "The capital of France is Paris."
        assert (
            len(res.transition_history) == 4
        )  # RECEIVED -> VALIDATING -> THINKING -> FINALIZING -> COMPLETED

    @pytest.mark.asyncio
    async def test_scenario_2_search_knowledge_and_final_answer(
        self,
        tool_registry: ToolRegistry,
        authorizer: DefaultToolAuthorizer,
        tool_executor: ToolExecutor,
        sample_context: ToolContext,
    ) -> None:
        # Step 1: Model proposes search_knowledge
        resp1 = LLMResponse(
            content="",
            model="test-model",
            actual_model="test-model",
            finish_reason=FinishReason.TOOL_CALLS,
            tool_calls=[
                {
                    "id": "call-rag-1",
                    "type": "function",
                    "function": {
                        "name": "search_knowledge",
                        "arguments": {"query": "encryption policy", "top_k": 1},
                    },
                }
            ],
            usage=UsageMetadata(prompt_tokens=50, completion_tokens=20, total_tokens=70),
        )
        # Step 2: Model receives chunks and produces final answer
        resp2 = LLMResponse(
            content="Customer data must be encrypted with AES-256-GCM [1].",
            model="test-model",
            actual_model="test-model",
            finish_reason=FinishReason.STOP,
            usage=UsageMetadata(prompt_tokens=150, completion_tokens=30, total_tokens=180),
        )

        provider = TestProvider(responses=[resp1, resp2])
        gateway = ModelGateway(provider=provider)
        engine = AgentExecutionEngine(
            model_gateway=gateway,
            registry=tool_registry,
            authorizer=authorizer,
            executor=tool_executor,
        )

        req = AgentRunRequest(task="What is the encryption policy?", context=sample_context)
        res = await engine.run(req)

        assert res.status == AgentStatus.COMPLETED
        assert res.termination_reason == TerminationReason.TASK_COMPLETED
        assert res.total_iterations == 2
        assert res.total_tool_calls == 1
        assert res.total_tokens_used == 250
        assert "AES-256-GCM" in (res.final_answer or "")
        assert len(res.step_history) == 3  # model_call -> tool_execution -> model_call

    @pytest.mark.asyncio
    async def test_scenario_3_calculate_and_final_answer(
        self,
        tool_registry: ToolRegistry,
        authorizer: DefaultToolAuthorizer,
        tool_executor: ToolExecutor,
        sample_context: ToolContext,
    ) -> None:
        resp1 = LLMResponse(
            content="",
            model="test-model",
            actual_model="test-model",
            finish_reason=FinishReason.TOOL_CALLS,
            tool_calls=[
                {
                    "id": "call-calc-1",
                    "type": "function",
                    "function": {
                        "name": "calculate",
                        "arguments": {"operation": "multiply", "a": 12.5, "b": 4.0},
                    },
                }
            ],
        )
        resp2 = LLMResponse(
            content="12.5 * 4 = 50.0",
            model="test-model",
            actual_model="test-model",
            finish_reason=FinishReason.STOP,
        )

        provider = TestProvider(responses=[resp1, resp2])
        gateway = ModelGateway(provider=provider)
        engine = AgentExecutionEngine(
            model_gateway=gateway,
            registry=tool_registry,
            authorizer=authorizer,
            executor=tool_executor,
        )

        req = AgentRunRequest(task="Calculate 12.5 * 4", context=sample_context)
        res = await engine.run(req)

        assert res.status == AgentStatus.COMPLETED
        assert res.total_iterations == 2
        assert res.total_tool_calls == 1
        assert "50" in (res.final_answer or "")

    @pytest.mark.asyncio
    async def test_scenario_4_invalid_tool_recovery(
        self,
        tool_registry: ToolRegistry,
        authorizer: DefaultToolAuthorizer,
        tool_executor: ToolExecutor,
        sample_context: ToolContext,
    ) -> None:
        # Step 1: Model calls non-existent tool
        resp1 = LLMResponse(
            content="",
            model="test-model",
            actual_model="test-model",
            finish_reason=FinishReason.TOOL_CALLS,
            tool_calls=[
                {
                    "id": "call-err-1",
                    "type": "function",
                    "function": {"name": "non_existent_tool", "arguments": {}},
                }
            ],
        )
        # Step 2: Model receives validation error and answers directly
        resp2 = LLMResponse(
            content="I was unable to find that tool, but I can answer directly.",
            model="test-model",
            actual_model="test-model",
            finish_reason=FinishReason.STOP,
        )

        provider = TestProvider(responses=[resp1, resp2])
        gateway = ModelGateway(provider=provider)
        engine = AgentExecutionEngine(
            model_gateway=gateway,
            registry=tool_registry,
            authorizer=authorizer,
            executor=tool_executor,
        )

        req = AgentRunRequest(task="Test recovery", context=sample_context)
        res = await engine.run(req)

        assert res.status == AgentStatus.COMPLETED
        assert res.total_iterations == 2
        assert res.total_tool_calls == 1  # count attempted tool call

    @pytest.mark.asyncio
    async def test_scenario_5_unauthorized_tool_call_rejected(
        self,
        tool_registry: ToolRegistry,
        sample_context: ToolContext,
    ) -> None:
        # Deny calculate tool
        authorizer = DefaultToolAuthorizer(tenant_denylists={"tenant-alpha": {"calculate"}})
        executor = ToolExecutor(registry=tool_registry, authorizer=authorizer)

        resp1 = LLMResponse(
            content="",
            model="test-model",
            actual_model="test-model",
            finish_reason=FinishReason.TOOL_CALLS,
            tool_calls=[
                {
                    "id": "call-unauth-1",
                    "type": "function",
                    "function": {
                        "name": "calculate",
                        "arguments": {"operation": "add", "a": 1, "b": 2},
                    },
                }
            ],
        )
        resp2 = LLMResponse(
            content="I am not authorized to perform calculation.",
            model="test-model",
            actual_model="test-model",
            finish_reason=FinishReason.STOP,
        )

        provider = TestProvider(responses=[resp1, resp2])
        gateway = ModelGateway(provider=provider)
        engine = AgentExecutionEngine(
            model_gateway=gateway,
            registry=tool_registry,
            authorizer=authorizer,
            executor=executor,
        )

        req = AgentRunRequest(task="Calculate 1+2", context=sample_context)
        res = await engine.run(req)

        assert res.status == AgentStatus.COMPLETED
        assert res.total_iterations == 2

    @pytest.mark.asyncio
    async def test_scenario_6_tool_timeout_handling(
        self,
        sample_context: ToolContext,
    ) -> None:
        from pydantic import BaseModel, ConfigDict

        from aegisai.agent.contracts import ToolRiskLevel
        from aegisai.agent.tool import Tool

        class TimeoutInput(BaseModel):
            model_config = ConfigDict(extra="forbid")
            msg: str = "test"

        class TimeoutOutput(BaseModel):
            model_config = ConfigDict(extra="forbid")
            res: str = "ok"

        class FastTimeoutTool(Tool):
            name = "fast_timeout"
            description = "Tool that times out quickly."
            risk_level = ToolRiskLevel.READ_ONLY
            input_schema = TimeoutInput
            output_schema = TimeoutOutput
            timeout_seconds = 0.05

            async def execute(self, arguments: BaseModel, context: ToolContext) -> BaseModel:
                await asyncio.sleep(0.5)
                return TimeoutOutput(res="ok")

        reg = ToolRegistry()
        reg.register(FastTimeoutTool())
        auth = DefaultToolAuthorizer()
        exec_engine = ToolExecutor(registry=reg, authorizer=auth)

        resp1 = LLMResponse(
            content="",
            model="test-model",
            actual_model="test-model",
            finish_reason=FinishReason.TOOL_CALLS,
            tool_calls=[
                {
                    "id": "call-timeout-1",
                    "type": "function",
                    "function": {"name": "fast_timeout", "arguments": {"msg": "hello"}},
                }
            ],
        )
        resp2 = LLMResponse(
            content="Tool timed out, providing fallback response.",
            model="test-model",
            actual_model="test-model",
            finish_reason=FinishReason.STOP,
        )

        provider = TestProvider(responses=[resp1, resp2])
        gateway = ModelGateway(provider=provider)
        engine = AgentExecutionEngine(
            model_gateway=gateway,
            registry=reg,
            authorizer=auth,
            executor=exec_engine,
        )

        req = AgentRunRequest(task="Timeout test", context=sample_context)
        res = await engine.run(req)

        assert res.status == AgentStatus.COMPLETED
        assert res.total_iterations == 2
        assert res.total_tool_calls == 1
        assert "fallback response" in (res.final_answer or "")

    @pytest.mark.asyncio
    async def test_scenario_7_repeated_failing_tool_triggers_failure(
        self,
        tool_registry: ToolRegistry,
        authorizer: DefaultToolAuthorizer,
        tool_executor: ToolExecutor,
        sample_context: ToolContext,
    ) -> None:
        # Queue 4 consecutive failing tool proposals
        failing_call = LLMResponse(
            content="",
            model="test-model",
            actual_model="test-model",
            finish_reason=FinishReason.TOOL_CALLS,
            tool_calls=[
                {
                    "id": "call-fail-step",
                    "type": "function",
                    "function": {
                        "name": "calculate",
                        "arguments": {"operation": "divide", "a": 10, "b": 0},
                    },
                }
            ],
        )

        provider = TestProvider(responses=[failing_call, failing_call, failing_call, failing_call])
        gateway = ModelGateway(provider=provider)
        limits = AgentLimits(max_consecutive_tool_failures=3)
        engine = AgentExecutionEngine(
            model_gateway=gateway,
            registry=tool_registry,
            authorizer=authorizer,
            executor=tool_executor,
            default_limits=limits,
        )

        req = AgentRunRequest(task="Repeated failure test", context=sample_context, limits=limits)
        res = await engine.run(req)

        assert res.status == AgentStatus.FAILED
        assert res.termination_reason == TerminationReason.REPEATED_TOOL_FAILURE

    @pytest.mark.asyncio
    async def test_scenario_8_model_provider_error_terminates_run(
        self,
        tool_registry: ToolRegistry,
        authorizer: DefaultToolAuthorizer,
        tool_executor: ToolExecutor,
        sample_context: ToolContext,
    ) -> None:
        provider = TestProvider(responses=[RuntimeError("OpenRouter 503 Service Unavailable")])
        gateway = ModelGateway(provider=provider)
        engine = AgentExecutionEngine(
            model_gateway=gateway,
            registry=tool_registry,
            authorizer=authorizer,
            executor=tool_executor,
        )

        req = AgentRunRequest(task="Provider fail test", context=sample_context)
        res = await engine.run(req)

        assert res.status == AgentStatus.FAILED
        assert res.termination_reason == TerminationReason.MODEL_ERROR

    @pytest.mark.asyncio
    async def test_scenario_9_max_iterations_exceeded(
        self,
        tool_registry: ToolRegistry,
        authorizer: DefaultToolAuthorizer,
        tool_executor: ToolExecutor,
        sample_context: ToolContext,
    ) -> None:
        tool_call = LLMResponse(
            content="",
            model="test-model",
            actual_model="test-model",
            finish_reason=FinishReason.TOOL_CALLS,
            tool_calls=[
                {
                    "id": "call-loop",
                    "type": "function",
                    "function": {
                        "name": "calculate",
                        "arguments": {"operation": "add", "a": 1, "b": 1},
                    },
                }
            ],
        )

        provider = TestProvider(responses=[tool_call] * 10)
        gateway = ModelGateway(provider=provider)
        limits = AgentLimits(max_iterations=3)
        engine = AgentExecutionEngine(
            model_gateway=gateway,
            registry=tool_registry,
            authorizer=authorizer,
            executor=tool_executor,
            default_limits=limits,
        )

        req = AgentRunRequest(task="Loop test", context=sample_context, limits=limits)
        res = await engine.run(req)

        assert res.status == AgentStatus.LIMIT_EXCEEDED
        assert res.termination_reason == TerminationReason.ITERATION_LIMIT
        assert res.total_iterations == 4  # Attempted 4th iteration when max was 3

    @pytest.mark.asyncio
    async def test_scenario_10_max_tool_calls_exceeded(
        self,
        tool_registry: ToolRegistry,
        authorizer: DefaultToolAuthorizer,
        tool_executor: ToolExecutor,
        sample_context: ToolContext,
    ) -> None:
        tool_call = LLMResponse(
            content="",
            model="test-model",
            actual_model="test-model",
            finish_reason=FinishReason.TOOL_CALLS,
            tool_calls=[
                {
                    "id": "call-t1",
                    "type": "function",
                    "function": {
                        "name": "calculate",
                        "arguments": {"operation": "add", "a": 1, "b": 1},
                    },
                },
                {
                    "id": "call-t2",
                    "type": "function",
                    "function": {
                        "name": "calculate",
                        "arguments": {"operation": "add", "a": 2, "b": 2},
                    },
                },
                {
                    "id": "call-t3",
                    "type": "function",
                    "function": {
                        "name": "calculate",
                        "arguments": {"operation": "add", "a": 3, "b": 3},
                    },
                },
            ],
        )

        provider = TestProvider(responses=[tool_call])
        gateway = ModelGateway(provider=provider)
        limits = AgentLimits(max_tool_calls=2)  # Limit to 2
        engine = AgentExecutionEngine(
            model_gateway=gateway,
            registry=tool_registry,
            authorizer=authorizer,
            executor=tool_executor,
            default_limits=limits,
        )

        req = AgentRunRequest(task="Tool limit test", context=sample_context, limits=limits)
        res = await engine.run(req)

        assert res.status == AgentStatus.LIMIT_EXCEEDED
        assert res.termination_reason == TerminationReason.TOOL_LIMIT

    @pytest.mark.asyncio
    async def test_scenario_11_external_cancellation(
        self,
        tool_registry: ToolRegistry,
        authorizer: DefaultToolAuthorizer,
        tool_executor: ToolExecutor,
        sample_context: ToolContext,
    ) -> None:
        provider = TestProvider(default_response="Should not be reached")
        gateway = ModelGateway(provider=provider)
        engine = AgentExecutionEngine(
            model_gateway=gateway,
            registry=tool_registry,
            authorizer=authorizer,
            executor=tool_executor,
        )

        # Cancel before run
        engine.cancel_run(sample_context.run_id)

        req = AgentRunRequest(task="Cancel test", context=sample_context)
        res = await engine.run(req)

        assert res.status == AgentStatus.CANCELLED
        assert res.termination_reason == TerminationReason.CANCELLED

    @pytest.mark.asyncio
    async def test_scenario_12_multiple_tool_calls_sequential_order(
        self,
        tool_registry: ToolRegistry,
        authorizer: DefaultToolAuthorizer,
        tool_executor: ToolExecutor,
        sample_context: ToolContext,
    ) -> None:
        resp1 = LLMResponse(
            content="",
            model="test-model",
            actual_model="test-model",
            finish_reason=FinishReason.TOOL_CALLS,
            tool_calls=[
                {
                    "id": "call-seq-1",
                    "type": "function",
                    "function": {
                        "name": "calculate",
                        "arguments": {"operation": "add", "a": 10, "b": 20},
                    },
                },
                {
                    "id": "call-seq-2",
                    "type": "function",
                    "function": {
                        "name": "calculate",
                        "arguments": {"operation": "multiply", "a": 5, "b": 6},
                    },
                },
            ],
        )
        resp2 = LLMResponse(
            content="10+20=30 and 5*6=30",
            model="test-model",
            actual_model="test-model",
            finish_reason=FinishReason.STOP,
        )

        provider = TestProvider(responses=[resp1, resp2])
        gateway = ModelGateway(provider=provider)
        engine = AgentExecutionEngine(
            model_gateway=gateway,
            registry=tool_registry,
            authorizer=authorizer,
            executor=tool_executor,
        )

        req = AgentRunRequest(task="Sequential multi-tool test", context=sample_context)
        res = await engine.run(req)

        assert res.status == AgentStatus.COMPLETED
        assert res.total_tool_calls == 2
        assert res.total_iterations == 2


# ─── Concurrency Isolation Tests ──────────────────────────────────────────────


class TestAgentExecutionEngineConcurrency:
    """Validate concurrency and cross-run isolation."""

    @pytest.mark.asyncio
    async def test_concurrent_agent_runs_isolation(
        self,
        tool_registry: ToolRegistry,
        authorizer: DefaultToolAuthorizer,
        tool_executor: ToolExecutor,
    ) -> None:
        async def execute_run(idx: int) -> AgentRunResult:
            provider = TestProvider(default_response=f"Answer for run {idx}")
            gateway = ModelGateway(provider=provider)
            engine = AgentExecutionEngine(
                model_gateway=gateway,
                registry=tool_registry,
                authorizer=authorizer,
                executor=tool_executor,
            )
            ctx = ToolContext(
                run_id=f"run-conc-{idx}",
                tenant_id=f"tenant-{idx}",
                request_id=f"req-conc-{idx}",
                idempotency_key=f"idem-conc-{idx}",
            )
            req = AgentRunRequest(task=f"Task {idx}", context=ctx)
            return await engine.run(req)

        runs = [execute_run(i) for i in range(8)]
        results = await asyncio.gather(*runs)

        assert len(results) == 8
        assert len({r.run_id for r in results}) == 8
        assert len({r.tenant_id for r in results}) == 8
        assert all(r.status == AgentStatus.COMPLETED for r in results)
        assert all(r.total_iterations == 1 for r in results)


# ─── Real RAG Agent Integration Test ──────────────────────────────────────────


class TestAgentRealRAGIntegration:
    """Integration test connecting AgentExecutionEngine to real RAG Pipeline."""

    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_agent_engine_with_real_rag_pipeline(self) -> None:
        if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
            pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set. Skipping real RAG agent integration.")

        from sqlalchemy import text
        from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

        from aegisai.rag.embeddings.test_provider import TestEmbeddingProvider
        from aegisai.rag.reranking.heuristic import HeuristicReranker
        from aegisai.rag.types import IngestDocumentRequest
        from aegisai.rag.vectorstore.pgvector import PGVectorStore

        test_db_url = "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test"
        engine_db = create_async_engine(test_db_url, echo=False)
        session_factory = async_sessionmaker(bind=engine_db, expire_on_commit=False)

        vector_store = PGVectorStore(session_factory=session_factory)
        embedding_provider = TestEmbeddingProvider()
        reranker = HeuristicReranker()
        rag_gateway = ModelGateway(provider=TestProvider())

        rag_pipeline = RAGPipeline(
            embedding_provider=embedding_provider,
            vector_store=vector_store,
            model_gateway=rag_gateway,
            reranker=reranker,
        )

        tenant_id = str(uuid.uuid4())
        async with session_factory() as session, session.begin():
            await session.execute(
                text("""
                INSERT INTO tenants (id, slug, name)
                VALUES (:id, :slug, :name)
                ON CONFLICT (id) DO NOTHING;
            """),
                {
                    "id": tenant_id,
                    "slug": f"agent-rag-{tenant_id[:8]}",
                    "name": "Agent RAG Tenant",
                },
            )

        doc = IngestDocumentRequest(
            title="SOC2 Audit Guidelines",
            content="All access tokens must expire within 15 minutes of inactivity.",
            source_type="doc",
        )
        await rag_pipeline.ingest_document(tenant_id=tenant_id, request=doc)

        search_tool = SearchKnowledgeTool(rag_pipeline=rag_pipeline)
        registry = ToolRegistry()
        registry.register(search_tool)
        authorizer = DefaultToolAuthorizer()
        tool_executor = ToolExecutor(registry=registry, authorizer=authorizer)

        # Scripted Fake Model: call search_knowledge -> produce final answer with citation
        resp1 = LLMResponse(
            content="",
            model="test-model",
            actual_model="test-model",
            finish_reason=FinishReason.TOOL_CALLS,
            tool_calls=[
                {
                    "id": "call-real-rag-1",
                    "type": "function",
                    "function": {
                        "name": "search_knowledge",
                        "arguments": {"query": "token expiration", "top_k": 1},
                    },
                }
            ],
        )
        resp2 = LLMResponse(
            content="According to SOC2 guidelines, access tokens expire within 15 minutes.",
            model="test-model",
            actual_model="test-model",
            finish_reason=FinishReason.STOP,
        )

        agent_provider = TestProvider(responses=[resp1, resp2])
        agent_gateway = ModelGateway(provider=agent_provider)
        agent_engine = AgentExecutionEngine(
            model_gateway=agent_gateway,
            registry=registry,
            authorizer=authorizer,
            executor=tool_executor,
        )

        context = ToolContext(
            run_id="run-real-rag-agent",
            tenant_id=tenant_id,
            request_id="req-real-rag-agent",
            idempotency_key="idem-real-rag-agent",
        )

        req = AgentRunRequest(task="What is the token expiration rule?", context=context)
        res = await agent_engine.run(req)

        assert res.status == AgentStatus.COMPLETED
        assert res.total_iterations == 2
        assert res.total_tool_calls == 1
        assert "15 minutes" in (res.final_answer or "")

        await engine_db.dispose()


# ─── Optional Live Model Smoke Test ───────────────────────────────────────────


class TestAgentLiveSmokeTest:
    """Optional live model smoke test (gated by AEGIS_AGENT_LIVE_TEST=1)."""

    @pytest.mark.live_llm
    @pytest.mark.asyncio
    async def test_live_agent_smoke(
        self,
        tool_registry: ToolRegistry,
        authorizer: DefaultToolAuthorizer,
        tool_executor: ToolExecutor,
        sample_context: ToolContext,
    ) -> None:
        if os.environ.get("AEGIS_AGENT_LIVE_TEST") != "1":
            pytest.skip("AEGIS_AGENT_LIVE_TEST=1 not set. Skipping live agent smoke test.")

        from aegisai.config import Settings
        from aegisai.models.providers.openrouter import OpenRouterProvider

        def _get_key() -> str:
            k = os.environ.get("OPENROUTER_API_KEY", "")
            if k and not k.startswith("test") and len(k) > 20:
                return k.strip().strip('"').strip("'")
            for depth in (4, 3, 2):
                candidate = os.path.join(os.path.dirname(__file__), *([".."] * depth), ".env")
                if os.path.exists(candidate):
                    with open(candidate, encoding="utf-8") as f:
                        for line in f:
                            if line.startswith("OPENROUTER_API_KEY="):
                                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                                if val and not val.startswith("test") and len(val) > 20:
                                    return val
            return ""

        api_key = _get_key()
        if not api_key:
            pytest.skip("No valid OPENROUTER_API_KEY found. Skipping live agent smoke test.")

        pinned_model = os.environ.get(
            "OPENROUTER_LIVE_TEST_MODEL", "nvidia/nemotron-3.5-lightning:free"
        )
        settings = Settings.model_validate(
            {
                "app_env": "development",
                "openrouter_api_key": api_key,
                "database_url": "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test",
                "secret_key": "test-secret-key-for-live-testing-1234",
                "primary_model": pinned_model,
            }
        )

        provider = OpenRouterProvider(api_key=api_key)
        gateway = ModelGateway(provider=provider, settings=settings)
        engine = AgentExecutionEngine(
            model_gateway=gateway,
            registry=tool_registry,
            authorizer=authorizer,
            executor=tool_executor,
        )

        req = AgentRunRequest(
            task="Calculate 45 + 55 and report the answer.",
            context=sample_context,
            model=pinned_model,
        )
        try:
            res = await engine.run(req)

            assert res.status == AgentStatus.COMPLETED
            assert res.final_answer is not None
            assert "100" in res.final_answer
        finally:
            await gateway.close()

