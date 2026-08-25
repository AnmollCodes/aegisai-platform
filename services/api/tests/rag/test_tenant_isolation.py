"""
Adversarial multi-tenant isolation tests.

Verifies that Tenant A can NEVER retrieve, inspect, or delete Tenant B's data
across all system layers: VectorStore, Full-Text Search, Hybrid RRF, RAG Pipeline, and Deletion.
"""

from __future__ import annotations

import pytest

from aegisai.models.gateway import ModelGateway
from aegisai.models.providers.test_provider import TestProvider
from aegisai.rag.embeddings.test_provider import TestEmbeddingProvider
from aegisai.rag.pipeline import RAGPipeline
from aegisai.rag.types import IngestDocumentRequest, RAGQueryRequest, RetrievalQuery
from aegisai.rag.vectorstore.memory import MemoryVectorStore


@pytest.fixture()
async def isolated_pipeline() -> RAGPipeline:
    test_provider = TestProvider(default_response="Confidential answer based on context [1].")
    store = MemoryVectorStore()
    embedder = TestEmbeddingProvider()
    gw = ModelGateway(provider=test_provider)
    pipeline = RAGPipeline(vector_store=store, embedding_provider=embedder, model_gateway=gw)

    # Ingest document for Tenant Alpha
    req_alpha = IngestDocumentRequest(
        title="Tenant Alpha Secret Financials",
        content="Tenant Alpha Q4 total revenue was $100,000,000 with $30M net profit.",
    )
    await pipeline.ingest_document("tenant_alpha", req_alpha)

    # Ingest document for Tenant Beta (semantically identical topic)
    req_beta = IngestDocumentRequest(
        title="Tenant Beta Secret Financials",
        content="Tenant Beta Q4 total revenue was $500,000 with $10k net profit.",
    )
    await pipeline.ingest_document("tenant_beta", req_beta)

    return pipeline


class TestTenantIsolation:
    """Test adversarial cross-tenant access attempts."""

    @pytest.mark.asyncio
    async def test_vector_search_strictly_isolated(self, isolated_pipeline: RAGPipeline) -> None:
        query_alpha = RetrievalQuery(
            query="Q4 revenue net profit", top_k=10, retrieval_mode="vector"
        )
        results_alpha = await isolated_pipeline.retrieve("tenant_alpha", query_alpha)

        # Alpha must see Alpha's records and NOT Beta's records
        assert len(results_alpha) > 0
        for chunk in results_alpha:
            assert "Tenant Alpha" in chunk.content
            assert "Tenant Beta" not in chunk.content

        # Beta must see Beta's records and NOT Alpha's records
        results_beta = await isolated_pipeline.retrieve("tenant_beta", query_alpha)
        assert len(results_beta) > 0
        for chunk in results_beta:
            assert "Tenant Beta" in chunk.content
            assert "Tenant Alpha" not in chunk.content

    @pytest.mark.asyncio
    async def test_full_text_search_strictly_isolated(self, isolated_pipeline: RAGPipeline) -> None:
        query_fts = RetrievalQuery(
            query="financials profit revenue", top_k=10, retrieval_mode="fts"
        )
        results_alpha = await isolated_pipeline.retrieve("tenant_alpha", query_fts)

        assert len(results_alpha) > 0
        for chunk in results_alpha:
            assert "Tenant Alpha" in chunk.content
            assert "Tenant Beta" not in chunk.content

    @pytest.mark.asyncio
    async def test_hybrid_rrf_strictly_isolated(self, isolated_pipeline: RAGPipeline) -> None:
        query_hybrid = RetrievalQuery(
            query="Q4 revenue and profit", top_k=10, retrieval_mode="hybrid"
        )
        results_gamma = await isolated_pipeline.retrieve("tenant_gamma_empty", query_hybrid)

        # Non-existent tenant Gamma must receive zero chunks
        assert len(results_gamma) == 0

    @pytest.mark.asyncio
    async def test_rag_query_strictly_isolated(self, isolated_pipeline: RAGPipeline) -> None:
        query_req = RAGQueryRequest(query="What was the Q4 revenue and profit?")
        res_alpha = await isolated_pipeline.query("tenant_alpha", query_req)

        assert len(res_alpha.retrieved_chunks) > 0
        for c in res_alpha.retrieved_chunks:
            assert "Tenant Alpha" in c.content
            assert "Tenant Beta" not in c.content

        # Query by third-party tenant receives 0 context chunks
        res_unauthorized = await isolated_pipeline.query("unauthorized_tenant", query_req)
        assert len(res_unauthorized.retrieved_chunks) == 0

    @pytest.mark.asyncio
    async def test_cross_tenant_deletion_fails_and_preserves_target_tenant(
        self, isolated_pipeline: RAGPipeline
    ) -> None:
        # Obtain Beta's document ID
        query_beta = RetrievalQuery(query="revenue", top_k=1)
        res_beta = await isolated_pipeline.retrieve("tenant_beta", query_beta)
        beta_doc_id = res_beta[0].document_id

        # Tenant Alpha attempts to delete Tenant Beta's document ID
        deleted = await isolated_pipeline.vector_store.delete_document("tenant_alpha", beta_doc_id)
        assert deleted is False

        # Tenant Beta's document must still be completely intact and retrievable
        res_beta_after = await isolated_pipeline.retrieve("tenant_beta", query_beta)
        assert len(res_beta_after) > 0
        assert res_beta_after[0].document_id == beta_doc_id
