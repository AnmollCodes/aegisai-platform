"""
AegisAI — PostgreSQL + pgvector Production Vector Store

Production implementation of VectorStore using PostgreSQL 16+, pgvector extension (vector(384)),
full-text search (tsvector + GIN), and Reciprocal Rank Fusion (RRF).
Enforces tenant isolation on all database operations at the data access layer.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any
from uuid import UUID

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from aegisai.database.connection import get_session_factory
from aegisai.database.models import Document, DocumentChunk
from aegisai.logging import get_logger
from aegisai.rag.types import ScoredChunk, TextChunk
from aegisai.rag.vectorstore.base import VectorStore

logger = get_logger(__name__)


class PGVectorStore(VectorStore):
    """Production PostgreSQL + pgvector VectorStore with strict tenant boundary enforcement."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession] | None = None) -> None:
        self._session_factory = session_factory or get_session_factory()

    async def add_document(
        self,
        tenant_id: str,
        document_id: str,
        title: str,
        source_type: str,
        content_hash: str,
        chunks: list[TextChunk],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Persist document and its embedded chunks in a single atomic database transaction."""
        t_id = UUID(tenant_id) if isinstance(tenant_id, str) and len(tenant_id) == 36 else tenant_id
        d_id = (
            UUID(document_id)
            if isinstance(document_id, str) and len(document_id) == 36
            else document_id
        )

        async with self._session_factory() as session, session.begin():
            # 1. Create document record
            doc = Document(
                id=d_id,
                tenant_id=t_id,
                title=title,
                source_type=source_type,
                content_hash=content_hash,
                doc_metadata=metadata or {},
            )
            session.add(doc)

            # 2. Create chunk records
            for chunk in chunks:
                c_id = (
                    UUID(chunk.chunk_id)
                    if isinstance(chunk.chunk_id, str) and len(chunk.chunk_id) == 36
                    else chunk.chunk_id
                )
                chunk_orm = DocumentChunk(
                    id=c_id,
                    tenant_id=t_id,
                    document_id=d_id,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    token_count=chunk.token_count,
                    embedding=chunk.embedding,
                    chunk_metadata=chunk.metadata.custom_metadata if chunk.metadata else {},
                )
                session.add(chunk_orm)

        logger.info(
            "pgvector_document_saved",
            tenant_id=str(tenant_id),
            document_id=str(document_id),
            chunks_count=len(chunks),
        )

    async def delete_document(self, tenant_id: str, document_id: str) -> bool:
        """Delete document and its chunks in a single transaction with tenant boundary check."""
        t_id = UUID(tenant_id) if isinstance(tenant_id, str) and len(tenant_id) == 36 else tenant_id
        d_id = (
            UUID(document_id)
            if isinstance(document_id, str) and len(document_id) == 36
            else document_id
        )

        async with self._session_factory() as session, session.begin():
            # Verify document exists and belongs to tenant
            stmt = select(Document).where(
                Document.tenant_id == t_id,
                Document.id == d_id,
            )
            result = await session.execute(stmt)
            doc = result.scalar_one_or_none()
            if doc is None:
                return False

            # Delete document (foreign key CASCADE removes chunks automatically)
            await session.delete(doc)
            return True

    async def find_by_content_hash(self, tenant_id: str, content_hash: str) -> str | None:
        """Check for existing document by content hash within tenant namespace."""
        t_id = UUID(tenant_id) if isinstance(tenant_id, str) and len(tenant_id) == 36 else tenant_id

        async with self._session_factory() as session:
            stmt = (
                select(Document.id)
                .where(
                    Document.tenant_id == t_id,
                    Document.content_hash == content_hash,
                )
                .limit(1)
            )
            result = await session.execute(stmt)
            row = result.scalar_one_or_none()
            return str(row) if row is not None else None

    async def search_vector(
        self,
        tenant_id: str,
        query_vector: list[float],
        top_k: int = 5,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[ScoredChunk]:
        """Dense vector similarity search using pgvector cosine distance <=> operator."""
        t_id = UUID(tenant_id) if isinstance(tenant_id, str) and len(tenant_id) == 36 else tenant_id

        async with self._session_factory() as session:
            # Format vector as string for pgvector query
            vec_str = "[" + ",".join(f"{x:.6f}" for x in query_vector) + "]"

            # Cosine distance operator <=> (distance: 0.0 = identical, 2.0 = opposite)
            # Cosine similarity = 1.0 - (embedding <=> CAST(:query_vector AS vector))
            sql = text("""
                SELECT
                    c.id AS chunk_id,
                    c.document_id AS document_id,
                    d.title AS document_title,
                    c.chunk_index AS chunk_index,
                    c.content AS content,
                    c.chunk_metadata AS metadata,
                    (1.0 - (c.embedding <=> CAST(:query_vector AS vector))) AS similarity
                FROM document_chunks c
                JOIN documents d ON c.document_id = d.id
                WHERE c.tenant_id = :tenant_id
                  AND c.embedding IS NOT NULL
                ORDER BY c.embedding <=> CAST(:query_vector AS vector) ASC
                LIMIT :limit;
            """)

            result = await session.execute(
                sql,
                {"tenant_id": t_id, "query_vector": vec_str, "limit": top_k},
            )
            rows = result.mappings().all()

            results: list[ScoredChunk] = []
            for row in rows:
                meta = row["metadata"] or {}
                if filter_metadata and not all(
                    meta.get(k) == v for k, v in filter_metadata.items()
                ):
                    continue

                sim = float(row["similarity"])
                results.append(
                    ScoredChunk(
                        chunk_id=str(row["chunk_id"]),
                        document_id=str(row["document_id"]),
                        document_title=str(row["document_title"]),
                        chunk_index=int(row["chunk_index"]),
                        content=str(row["content"]),
                        vector_score=round(sim, 4),
                        final_score=round(sim, 4),
                        metadata=meta,
                    )
                )

            return results

    async def search_fts(
        self,
        tenant_id: str,
        query_text: str,
        top_k: int = 5,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[ScoredChunk]:
        """Sparse keyword search using PostgreSQL full-text search (tsvector + ts_rank_cd)."""
        t_id = UUID(tenant_id) if isinstance(tenant_id, str) and len(tenant_id) == 36 else tenant_id

        async with self._session_factory() as session:
            sql = text("""
                SELECT
                    c.id AS chunk_id,
                    c.document_id AS document_id,
                    d.title AS document_title,
                    c.chunk_index AS chunk_index,
                    c.content AS content,
                    c.chunk_metadata AS metadata,
                    ts_rank_cd(
                        to_tsvector('english', c.content),
                        plainto_tsquery('english', :query)
                    ) AS rank_score
                FROM document_chunks c
                JOIN documents d ON c.document_id = d.id
                WHERE c.tenant_id = :tenant_id
                  AND to_tsvector('english', c.content) @@ plainto_tsquery('english', :query)
                ORDER BY rank_score DESC
                LIMIT :limit;
            """)

            result = await session.execute(
                sql,
                {"tenant_id": t_id, "query": query_text, "limit": top_k},
            )
            rows = result.mappings().all()

            results: list[ScoredChunk] = []
            for row in rows:
                meta = row["metadata"] or {}
                if filter_metadata and not all(
                    meta.get(k) == v for k, v in filter_metadata.items()
                ):
                    continue

                score = float(row["rank_score"])
                results.append(
                    ScoredChunk(
                        chunk_id=str(row["chunk_id"]),
                        document_id=str(row["document_id"]),
                        document_title=str(row["document_title"]),
                        chunk_index=int(row["chunk_index"]),
                        content=str(row["content"]),
                        fts_score=round(score, 4),
                        final_score=round(score, 4),
                        metadata=meta,
                    )
                )

            return results

    async def search_hybrid(
        self,
        tenant_id: str,
        query_text: str,
        query_vector: list[float],
        top_k: int = 5,
        vector_weight: float = 0.6,
        fts_weight: float = 0.4,
        rrf_k: int = 60,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[ScoredChunk]:
        """Hybrid search combining pgvector dense search and PostgreSQL FTS with RRF."""
        pool_size = max(top_k * 3, 20)
        vec_results = await self.search_vector(
            tenant_id, query_vector, top_k=pool_size, filter_metadata=filter_metadata
        )
        fts_results = await self.search_fts(
            tenant_id, query_text, top_k=pool_size, filter_metadata=filter_metadata
        )

        # Reciprocal Rank Fusion
        chunk_map: dict[str, ScoredChunk] = {}
        rrf_scores: dict[str, float] = defaultdict(float)

        for rank, item in enumerate(vec_results):
            cid = item.chunk_id
            chunk_map[cid] = item
            rrf_scores[cid] += vector_weight / (rrf_k + rank + 1)

        for rank, item in enumerate(fts_results):
            cid = item.chunk_id
            if cid not in chunk_map:
                chunk_map[cid] = item
            else:
                chunk_map[cid].fts_score = item.fts_score
            rrf_scores[cid] += fts_weight / (rrf_k + rank + 1)

        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        top_ids = sorted_ids[:top_k]

        final_results: list[ScoredChunk] = []
        for cid in top_ids:
            chunk = chunk_map[cid]
            chunk.rrf_score = round(rrf_scores[cid], 5)
            chunk.final_score = chunk.rrf_score
            final_results.append(chunk)

        return final_results
