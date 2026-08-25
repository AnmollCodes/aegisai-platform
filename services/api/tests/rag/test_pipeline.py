"""Unit tests for the complete RAGPipeline."""

from __future__ import annotations

import pytest

from aegisai.models.gateway import ModelGateway
from aegisai.models.providers.test_provider import TestProvider
from aegisai.rag.embeddings.test_provider import TestEmbeddingProvider
from aegisai.rag.pipeline import RAGPipeline
from aegisai.rag.types import IngestDocumentRequest, RAGQueryRequest
from aegisai.rag.vectorstore.memory import MemoryVectorStore


@pytest.fixture()
def rag_pipeline() -> RAGPipeline:
    default_ans = "Customer data is encrypted with AES-256-GCM at rest and TLS 1.3 in transit [1]."
    test_provider = TestProvider(default_response=default_ans)
    model_gw = ModelGateway(provider=test_provider)
    vector_store = MemoryVectorStore()
    embedder = TestEmbeddingProvider()

    return RAGPipeline(
        vector_store=vector_store,
        embedding_provider=embedder,
        model_gateway=model_gw,
    )


class TestRAGPipeline:
    """Test full RAG lifecycle: Ingest -> Deduplicate -> Query -> Citations."""

    @pytest.mark.asyncio
    async def test_ingest_and_query_flow(self, rag_pipeline: RAGPipeline) -> None:
        # 1. Ingest document
        ingest_req = IngestDocumentRequest(
            title="Security Guidelines",
            content="Customer data is encrypted with AES-256-GCM at rest and TLS 1.3 in transit.",
            source_type="markdown",
        )
        ingest_res = await rag_pipeline.ingest_document("tenant_test", ingest_req)

        assert ingest_res.is_duplicate is False
        assert ingest_res.total_chunks == 1
        assert ingest_res.document_id != ""

        # 2. Query knowledge
        query_req = RAGQueryRequest(
            query="What encryption algorithms are used for customer data?",
            prompt_version="answer_v1",
            retrieval_config="config_v1",
        )
        response = await rag_pipeline.query("tenant_test", query_req)

        assert response.answer != ""
        assert len(response.citations) > 0
        assert response.citations[0].citation_index == 1
        assert response.citations[0].document_title == "Security Guidelines"
        assert response.is_grounded is True
        assert len(response.retrieved_chunks) > 0

    @pytest.mark.asyncio
    async def test_duplicate_document_detected(self, rag_pipeline: RAGPipeline) -> None:
        ingest_req = IngestDocumentRequest(
            title="Doc A",
            content="Same exact content for testing deduplication hash.",
        )
        res1 = await rag_pipeline.ingest_document("tenant_test", ingest_req)
        res2 = await rag_pipeline.ingest_document("tenant_test", ingest_req)

        assert res1.is_duplicate is False
        assert res2.is_duplicate is True
        assert res2.document_id == res1.document_id

    @pytest.mark.asyncio
    async def test_different_tenant_cannot_see_documents(self, rag_pipeline: RAGPipeline) -> None:
        ingest_req = IngestDocumentRequest(
            title="Confidential Tenant X",
            content="Secret alpha project data.",
        )
        await rag_pipeline.ingest_document("tenant_x", ingest_req)

        # Tenant Y queries
        query_req = RAGQueryRequest(query="Secret alpha project")
        response = await rag_pipeline.query("tenant_y", query_req)

        # No chunks retrieved for Tenant Y
        assert len(response.retrieved_chunks) == 0
