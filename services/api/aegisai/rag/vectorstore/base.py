"""
AegisAI — Vector Store Abstract Interface

Defines the pluggable storage and retrieval interface for dense embeddings,
full-text sparse search, and Reciprocal Rank Fusion (RRF) hybrid search.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from aegisai.rag.types import ScoredChunk, TextChunk


class VectorStore(ABC):
    """Abstract interface for knowledge vector and full-text stores."""

    @abstractmethod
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
        """Store document metadata and embedded chunks."""
        pass

    @abstractmethod
    async def delete_document(self, tenant_id: str, document_id: str) -> bool:
        """Delete a document and all associated chunks."""
        pass

    @abstractmethod
    async def find_by_content_hash(self, tenant_id: str, content_hash: str) -> str | None:
        """Check if a document with this content hash already exists for the tenant."""
        pass

    @abstractmethod
    async def search_vector(
        self,
        tenant_id: str,
        query_vector: list[float],
        top_k: int = 5,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[ScoredChunk]:
        """Perform dense vector similarity search."""
        pass

    @abstractmethod
    async def search_fts(
        self,
        tenant_id: str,
        query_text: str,
        top_k: int = 5,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[ScoredChunk]:
        """Perform sparse full-text keyword search."""
        pass

    @abstractmethod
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
        """Perform hybrid search combining vector and full-text search with RRF."""
        pass
