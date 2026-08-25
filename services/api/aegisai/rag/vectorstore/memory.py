"""
AegisAI — In-Memory Vector Store

Provides fast, deterministic in-memory vector and keyword search
with Reciprocal Rank Fusion (RRF) for unit tests and local development.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from aegisai.rag.types import ScoredChunk, TextChunk
from aegisai.rag.vectorstore.base import VectorStore


class StoredDoc:
    def __init__(
        self,
        tenant_id: str,
        document_id: str,
        title: str,
        source_type: str,
        content_hash: str,
        metadata: dict[str, Any],
    ) -> None:
        self.tenant_id = tenant_id
        self.document_id = document_id
        self.title = title
        self.source_type = source_type
        self.content_hash = content_hash
        self.metadata = metadata
        self.chunks: list[TextChunk] = []


class MemoryVectorStore(VectorStore):
    """In-memory implementation of VectorStore."""

    def __init__(self) -> None:
        # tenant_id -> list of StoredDoc
        self._tenants_docs: dict[str, dict[str, StoredDoc]] = defaultdict(dict)
        # tenant_id -> list of (doc_id, TextChunk)
        self._tenants_chunks: dict[str, list[TextChunk]] = defaultdict(list)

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
        doc = StoredDoc(
            tenant_id=tenant_id,
            document_id=document_id,
            title=title,
            source_type=source_type,
            content_hash=content_hash,
            metadata=metadata or {},
        )
        doc.chunks = list(chunks)
        self._tenants_docs[tenant_id][document_id] = doc

        # Remove any existing chunks for this document
        self._tenants_chunks[tenant_id] = [
            c for c in self._tenants_chunks[tenant_id] if c.document_id != document_id
        ]
        # Append new chunks
        self._tenants_chunks[tenant_id].extend(chunks)

    async def delete_document(self, tenant_id: str, document_id: str) -> bool:
        if tenant_id in self._tenants_docs and document_id in self._tenants_docs[tenant_id]:
            del self._tenants_docs[tenant_id][document_id]
            self._tenants_chunks[tenant_id] = [
                c for c in self._tenants_chunks[tenant_id] if c.document_id != document_id
            ]
            return True
        return False

    async def find_by_content_hash(self, tenant_id: str, content_hash: str) -> str | None:
        docs = self._tenants_docs.get(tenant_id, {})
        for doc in docs.values():
            if doc.content_hash == content_hash:
                return doc.document_id
        return None

    def _cosine_similarity(self, v1: list[float], v2: list[float]) -> float:
        """Compute cosine similarity between two float vectors."""
        if len(v1) != len(v2) or not v1:
            return 0.0
        dot = sum(a * b for a, b in zip(v1, v2, strict=False))
        return float(dot)

    def _keyword_score(self, query_terms: list[str], content: str) -> float:
        """Calculate token-overlap BM25-like keyword relevance score."""
        content_lower = content.lower()
        words = content_lower.split()
        if not words:
            return 0.0

        score = 0.0
        for term in query_terms:
            tf = words.count(term)
            if tf > 0:
                # Sub-linear term frequency scaling
                score += (1.0 + math.log(tf)) * (1.0 / (1.0 + 0.05 * len(words)))
        return score

    def _matches_filter(self, chunk: TextChunk, filter_metadata: dict[str, Any] | None) -> bool:
        """Check if chunk metadata matches filter criteria."""
        if not filter_metadata:
            return True
        meta = (chunk.metadata.custom_metadata if chunk.metadata else {}) or {}
        return all(meta.get(k) == v for k, v in filter_metadata.items())

    async def search_vector(
        self,
        tenant_id: str,
        query_vector: list[float],
        top_k: int = 5,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[ScoredChunk]:
        chunks = self._tenants_chunks.get(tenant_id, [])
        scored: list[tuple[float, TextChunk]] = []

        for chunk in chunks:
            if not self._matches_filter(chunk, filter_metadata):
                continue
            if chunk.embedding is not None:
                sim = self._cosine_similarity(query_vector, chunk.embedding)
                scored.append((sim, chunk))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:top_k]

        docs_map = self._tenants_docs.get(tenant_id, {})
        results: list[ScoredChunk] = []
        for sim, c in top:
            doc = docs_map.get(c.document_id)
            doc_title = doc.title if doc else (c.metadata.document_title if c.metadata else "")
            results.append(
                ScoredChunk(
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    document_title=doc_title,
                    chunk_index=c.chunk_index,
                    content=c.content,
                    vector_score=round(sim, 4),
                    final_score=round(sim, 4),
                    metadata=c.metadata.custom_metadata if c.metadata else {},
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
        chunks = self._tenants_chunks.get(tenant_id, [])
        query_terms = [t.lower() for t in query_text.split() if len(t) > 1]
        if not query_terms:
            return []

        scored: list[tuple[float, TextChunk]] = []
        for chunk in chunks:
            if not self._matches_filter(chunk, filter_metadata):
                continue
            s = self._keyword_score(query_terms, chunk.content)
            if s > 0.0:
                scored.append((s, chunk))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:top_k]

        docs_map = self._tenants_docs.get(tenant_id, {})
        results: list[ScoredChunk] = []
        for s, c in top:
            doc = docs_map.get(c.document_id)
            doc_title = doc.title if doc else (c.metadata.document_title if c.metadata else "")
            results.append(
                ScoredChunk(
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    document_title=doc_title,
                    chunk_index=c.chunk_index,
                    content=c.content,
                    fts_score=round(s, 4),
                    final_score=round(s, 4),
                    metadata=c.metadata.custom_metadata if c.metadata else {},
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
        # Fetch candidate pools from both methods (larger pool for fusion)
        pool_size = max(top_k * 3, 20)
        vector_results = await self.search_vector(
            tenant_id, query_vector, top_k=pool_size, filter_metadata=filter_metadata
        )
        fts_results = await self.search_fts(
            tenant_id, query_text, top_k=pool_size, filter_metadata=filter_metadata
        )

        # Build RRF fused score table
        chunk_map: dict[str, ScoredChunk] = {}
        rrf_scores: dict[str, float] = defaultdict(float)

        for rank, item in enumerate(vector_results):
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

        # Sort by fused score
        sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
        top_ids = sorted_ids[:top_k]

        final_results: list[ScoredChunk] = []
        for cid in top_ids:
            chunk = chunk_map[cid]
            chunk.rrf_score = round(rrf_scores[cid], 5)
            chunk.final_score = chunk.rrf_score
            final_results.append(chunk)

        return final_results
