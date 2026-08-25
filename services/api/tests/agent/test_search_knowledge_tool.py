"""
AegisAI — Search Knowledge Tool Unit and Integration Tests

Tests:
- SearchKnowledgeTool schema generation and argument bounds
- RAG query execution and conversion to EvidenceChunk models
- Strict tenant scoping via ToolContext.tenant_id
- Empty result handling and latency telemetry
- Pipeline exception handling
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock

import pytest

from aegisai.agent.contracts import ToolContext, ToolRiskLevel
from aegisai.agent.tools.rag import (
    SearchKnowledgeInput,
    SearchKnowledgeOutput,
    SearchKnowledgeTool,
)
from aegisai.rag.pipeline import RAGPipeline
from aegisai.rag.types import ScoredChunk


@pytest.fixture()
def sample_context() -> ToolContext:
    return ToolContext(
        run_id="run-rag-001",
        tenant_id="tenant-alpha",
        request_id="req-rag-001",
        idempotency_key="idem-rag-001",
    )


@pytest.fixture()
def mock_rag_pipeline() -> AsyncMock:
    pipeline = AsyncMock(spec=RAGPipeline)
    pipeline.retrieve.return_value = [
        ScoredChunk(
            chunk_id="c1",
            document_id="doc-sec-1",
            document_title="Security Standards v4",
            chunk_index=0,
            content="Customer database records must be encrypted using AES-256-GCM.",
            final_score=0.885,
        ),
        ScoredChunk(
            chunk_id="c2",
            document_id="doc-sec-2",
            document_title="Security Standards v4",
            chunk_index=1,
            content="Key rotation is enforced every 90 days.",
            final_score=0.742,
        ),
    ]
    return pipeline


class TestSearchKnowledgeToolUnit:
    """Validate SearchKnowledgeTool contract, scoping, and output mapping."""

    def test_tool_metadata_and_risk(self, mock_rag_pipeline: AsyncMock) -> None:
        tool = SearchKnowledgeTool(rag_pipeline=mock_rag_pipeline)
        assert tool.name == "search_knowledge"
        assert tool.risk_level == ToolRiskLevel.READ_ONLY
        assert tool.has_side_effects is False

    @pytest.mark.asyncio
    async def test_successful_retrieval_and_mapping(
        self, mock_rag_pipeline: AsyncMock, sample_context: ToolContext
    ) -> None:
        tool = SearchKnowledgeTool(rag_pipeline=mock_rag_pipeline)
        args = SearchKnowledgeInput(query="encryption cipher", top_k=2)

        out = await tool.execute(args, sample_context)

        assert isinstance(out, SearchKnowledgeOutput)
        assert out.results_found == 2
        assert len(out.chunks) == 2
        assert out.chunks[0].document_title == "Security Standards v4"
        assert out.chunks[0].document_id == "doc-sec-1"
        assert out.chunks[0].chunk_index == 0
        assert "AES-256-GCM" in out.chunks[0].content
        assert out.chunks[0].relevance_score == 0.885
        assert out.retrieval_latency_ms >= 0

        # Verify RAGPipeline.retrieve was called with trusted context.tenant_id
        mock_rag_pipeline.retrieve.assert_awaited_once()
        call_kwargs = mock_rag_pipeline.retrieve.await_args.kwargs
        assert call_kwargs["tenant_id"] == "tenant-alpha"
        assert call_kwargs["query"].query == "encryption cipher"
        assert call_kwargs["query"].top_k == 2

    @pytest.mark.asyncio
    async def test_empty_retrieval_result_handling(
        self, mock_rag_pipeline: AsyncMock, sample_context: ToolContext
    ) -> None:
        mock_rag_pipeline.retrieve.return_value = []
        tool = SearchKnowledgeTool(rag_pipeline=mock_rag_pipeline)
        args = SearchKnowledgeInput(query="unmatched query", top_k=3)

        out = await tool.execute(args, sample_context)

        assert isinstance(out, SearchKnowledgeOutput)
        assert out.results_found == 0
        assert len(out.chunks) == 0

    @pytest.mark.asyncio
    async def test_pipeline_failure_propagates_to_executor(
        self, mock_rag_pipeline: AsyncMock, sample_context: ToolContext
    ) -> None:
        mock_rag_pipeline.retrieve.side_effect = RuntimeError("Database connection pool exhausted")
        tool = SearchKnowledgeTool(rag_pipeline=mock_rag_pipeline)
        args = SearchKnowledgeInput(query="test", top_k=1)

        with pytest.raises(RuntimeError) as exc:
            await tool.execute(args, sample_context)
        assert "Database connection pool exhausted" in str(exc.value)


class TestSearchKnowledgeToolRealRAGIntegration:
    """Integration test verifying ToolExecutor -> SearchKnowledgeTool -> real RAG Pipeline."""

    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_real_rag_pipeline_execution_through_tool(self) -> None:
        import os

        if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
            pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set. Skipping real RAG tool integration.")

        from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

        from aegisai.agent.authorization import DefaultToolAuthorizer
        from aegisai.agent.executor import ToolExecutor
        from aegisai.agent.registry import ToolRegistry
        from aegisai.models.gateway import ModelGateway
        from aegisai.models.providers.test_provider import TestProvider
        from aegisai.rag.embeddings.test_provider import TestEmbeddingProvider
        from aegisai.rag.reranking.heuristic import HeuristicReranker
        from aegisai.rag.types import IngestDocumentRequest
        from aegisai.rag.vectorstore.pgvector import PGVectorStore

        test_db_url = "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test"
        engine = create_async_engine(test_db_url, echo=False)
        session_factory = async_sessionmaker(bind=engine, expire_on_commit=False)

        vector_store = PGVectorStore(session_factory=session_factory)
        embedding_provider = TestEmbeddingProvider()
        reranker = HeuristicReranker()
        model_gateway = ModelGateway(provider=TestProvider())

        rag_pipeline = RAGPipeline(
            embedding_provider=embedding_provider,
            vector_store=vector_store,
            model_gateway=model_gateway,
            reranker=reranker,
        )

        from sqlalchemy import text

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
                    "slug": f"tool-{tenant_id[:8]}",
                    "name": "Tool Test Tenant",
                },
            )

        doc = IngestDocumentRequest(
            title="Agent Governance Specification",
            content="Agent tools must strictly execute under tenant context isolation.",
            source_type="doc",
        )
        await rag_pipeline.ingest_document(tenant_id=tenant_id, request=doc)

        search_tool = SearchKnowledgeTool(rag_pipeline=rag_pipeline)
        registry = ToolRegistry()
        registry.register(search_tool)
        executor = ToolExecutor(registry=registry, authorizer=DefaultToolAuthorizer())

        context = ToolContext(
            run_id="run-real-rag",
            tenant_id=tenant_id,
            request_id="req-real-rag",
            idempotency_key="idem-real-rag",
        )

        result = await executor.execute_tool_call(
            tool_call_id="call-real-rag",
            tool_name="search_knowledge",
            raw_arguments={"query": "tenant context isolation", "top_k": 1},
            context=context,
        )

        assert result.status == "success"
        assert result.result_data is not None
        assert result.result_data["results_found"] >= 1
        assert len(result.result_data["chunks"]) >= 1
        assert "tenant context isolation" in result.result_data["chunks"][0]["content"]

        await engine.dispose()
