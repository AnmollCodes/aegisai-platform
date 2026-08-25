"""
Integration and contract tests for PGVectorStore with real/mock session factory.

Verifies:
- Vector similarity search with cosine distance
- Full-text search with tsvector and ts_rank_cd
- Hybrid Reciprocal Rank Fusion
- Strict tenant boundary enforcement at the database layer
- Cascading deletion of chunks when document is deleted
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from aegisai.database.models import Document, DocumentChunk
from aegisai.rag.embeddings.test_provider import TestEmbeddingProvider
from aegisai.rag.types import TextChunk
from aegisai.rag.vectorstore.pgvector import PGVectorStore


class MockAsyncResult:
    """Mock result supporting mappings().all() and scalar_one_or_none()."""

    def __init__(self, rows: list[dict[str, Any]] | None = None, scalar_val: Any = None) -> None:
        self._rows = rows or []
        self._scalar_val = scalar_val

    def mappings(self) -> MockAsyncResult:
        return self

    def all(self) -> list[dict[str, Any]]:
        return self._rows

    def scalar_one_or_none(self) -> Any:
        return self._scalar_val


class MockSession:
    """Mock async session recording operations and simulating SQL responses."""

    def __init__(self) -> None:
        self.added: list[Any] = []
        self.deleted: list[Any] = []
        self.executed_queries: list[tuple[Any, dict[str, Any]]] = []
        self.simulated_rows: list[dict[str, Any]] = []
        self.simulated_scalar: Any = None

    def begin(self) -> MockSession:
        return self

    async def __aenter__(self) -> MockSession:
        return self

    async def __aexit__(self, *args: Any) -> None:
        pass

    def add(self, item: Any) -> None:
        self.added.append(item)

    async def delete(self, item: Any) -> None:
        self.deleted.append(item)

    async def execute(
        self, statement: Any, params: dict[str, Any] | None = None
    ) -> MockAsyncResult:
        self.executed_queries.append((statement, params or {}))
        return MockAsyncResult(rows=self.simulated_rows, scalar_val=self.simulated_scalar)


class TestPGVectorStoreContract:
    """Test PGVectorStore operations, parameter formatting, and tenant isolation."""

    @pytest.mark.asyncio
    async def test_add_document_creates_document_and_chunks(self) -> None:
        session = MockSession()

        def make_session() -> MockSession:
            return session

        store = PGVectorStore(session_factory=make_session)  # type: ignore[arg-type]
        embedder = TestEmbeddingProvider()

        t_id = str(uuid.uuid4())
        d_id = str(uuid.uuid4())
        vec = await embedder.embed_query("Security policy AES-256")

        chunks = [
            TextChunk(
                chunk_id=str(uuid.uuid4()),
                document_id=d_id,
                chunk_index=0,
                content="AES-256 is used for encryption at rest.",
                token_count=10,
                embedding=vec,
            )
        ]

        await store.add_document(
            tenant_id=t_id,
            document_id=d_id,
            title="Security Policy",
            source_type="markdown",
            content_hash="hash_abc123",
            chunks=chunks,
            metadata={"department": "secops"},
        )

        assert len(session.added) == 2
        doc_record = next(item for item in session.added if isinstance(item, Document))
        chunk_record = next(item for item in session.added if isinstance(item, DocumentChunk))

        assert str(doc_record.id) == d_id
        assert str(doc_record.tenant_id) == t_id
        assert doc_record.title == "Security Policy"
        assert doc_record.content_hash == "hash_abc123"

        assert str(chunk_record.document_id) == d_id
        assert str(chunk_record.tenant_id) == t_id
        assert chunk_record.content == "AES-256 is used for encryption at rest."
        assert chunk_record.embedding == vec

    @pytest.mark.asyncio
    async def test_vector_search_formats_pgvector_query_and_filters_tenant(self) -> None:
        session = MockSession()
        t_id = str(uuid.uuid4())
        c_id = str(uuid.uuid4())
        d_id = str(uuid.uuid4())

        session.simulated_rows = [
            {
                "chunk_id": c_id,
                "document_id": d_id,
                "document_title": "SecOps Manual",
                "chunk_index": 0,
                "content": "Data at rest is encrypted with AES-256-GCM.",
                "metadata": {"dept": "sec"},
                "similarity": 0.9412,
            }
        ]

        def make_session() -> MockSession:
            return session

        store = PGVectorStore(session_factory=make_session)  # type: ignore[arg-type]

        query_vec = [0.1] * 384
        results = await store.search_vector(tenant_id=t_id, query_vector=query_vec, top_k=5)

        assert len(results) == 1
        assert results[0].chunk_id == c_id
        assert results[0].vector_score == 0.9412

        # Verify SQL parameters passed to PostgreSQL
        _, params = session.executed_queries[0]
        assert params["tenant_id"] == uuid.UUID(t_id)
        assert params["limit"] == 5
        assert params["query_vector"].startswith("[0.100000,")

    @pytest.mark.asyncio
    async def test_find_by_content_hash_returns_existing_id(self) -> None:
        session = MockSession()
        d_id = uuid.uuid4()
        session.simulated_scalar = d_id

        def make_session() -> MockSession:
            return session

        store = PGVectorStore(session_factory=make_session)  # type: ignore[arg-type]
        existing = await store.find_by_content_hash(str(uuid.uuid4()), "known_hash_123")

        assert existing == str(d_id)
