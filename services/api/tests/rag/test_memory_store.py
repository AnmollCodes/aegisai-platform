"""Unit tests for MemoryVectorStore."""

from __future__ import annotations

import pytest

from aegisai.rag.embeddings.test_provider import TestEmbeddingProvider
from aegisai.rag.types import TextChunk
from aegisai.rag.vectorstore.memory import MemoryVectorStore


@pytest.fixture()
async def populated_store() -> tuple[MemoryVectorStore, TestEmbeddingProvider]:
    store = MemoryVectorStore()
    embedding_provider = TestEmbeddingProvider()

    c1 = "PostgreSQL database backups are performed every 24 hours at 02:00 UTC."
    c2 = "The encryption algorithm for data at rest is AES-256-GCM."
    c3 = "API rate limits allow 20 requests per minute on the free tier."

    vec1 = await embedding_provider.embed_query(c1)
    vec2 = await embedding_provider.embed_query(c2)
    vec3 = await embedding_provider.embed_query(c3)

    chunks = [
        TextChunk(chunk_id="c_1", document_id="doc_all", chunk_index=0, content=c1, embedding=vec1),
        TextChunk(chunk_id="c_2", document_id="doc_all", chunk_index=1, content=c2, embedding=vec2),
        TextChunk(chunk_id="c_3", document_id="doc_all", chunk_index=2, content=c3, embedding=vec3),
    ]

    await store.add_document(
        tenant_id="tenant_a",
        document_id="doc_all",
        title="Operations Manual",
        source_type="markdown",
        content_hash="hash_123",
        chunks=chunks,
    )
    return store, embedding_provider


class TestMemoryVectorStore:
    """Test vector similarity, full-text search, and multi-tenant partitioning."""

    @pytest.mark.asyncio
    async def test_vector_search_finds_relevant_chunk(
        self, populated_store: tuple[MemoryVectorStore, TestEmbeddingProvider]
    ) -> None:
        store, embedder = populated_store
        query_vec = await embedder.embed_query("How often are database backups taken?")

        results = await store.search_vector("tenant_a", query_vec, top_k=2)

        assert len(results) > 0
        top_result = results[0]
        assert top_result.chunk_id == "c_1"
        assert "backups" in top_result.content.lower()
        assert top_result.vector_score is not None
        assert top_result.vector_score > 0.0

    @pytest.mark.asyncio
    async def test_full_text_search(
        self, populated_store: tuple[MemoryVectorStore, TestEmbeddingProvider]
    ) -> None:
        store, _ = populated_store
        results = await store.search_fts("tenant_a", "AES-256 encryption", top_k=2)

        assert len(results) > 0
        assert "AES-256" in results[0].content

    @pytest.mark.asyncio
    async def test_hybrid_rrf_search(
        self, populated_store: tuple[MemoryVectorStore, TestEmbeddingProvider]
    ) -> None:
        store, embedder = populated_store
        query = "What are the API rate limits?"
        query_vec = await embedder.embed_query(query)

        results = await store.search_hybrid(
            tenant_id="tenant_a",
            query_text=query,
            query_vector=query_vec,
            top_k=2,
            vector_weight=0.6,
            fts_weight=0.4,
        )

        assert len(results) > 0
        assert "rate limits" in results[0].content.lower()
        assert results[0].rrf_score is not None

    @pytest.mark.asyncio
    async def test_multi_tenant_isolation(
        self, populated_store: tuple[MemoryVectorStore, TestEmbeddingProvider]
    ) -> None:
        store, embedder = populated_store
        query_vec = await embedder.embed_query("backups")

        # Tenant B should see 0 results
        results = await store.search_vector("tenant_b_isolated", query_vec, top_k=5)
        assert len(results) == 0

    @pytest.mark.asyncio
    async def test_delete_document_cascades(
        self, populated_store: tuple[MemoryVectorStore, TestEmbeddingProvider]
    ) -> None:
        store, embedder = populated_store
        query_vec = await embedder.embed_query("backups")

        # Delete document
        deleted = await store.delete_document("tenant_a", "doc_all")
        assert deleted is True

        # Searching should now return empty
        results = await store.search_vector("tenant_a", query_vec, top_k=5)
        assert len(results) == 0
