"""
AegisAI — Reranker Abstract Base Class

Defines the interface for post-retrieval cross-encoder re-scoring of candidate passages.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from aegisai.rag.types import ScoredChunk


class Reranker(ABC):
    """Abstract interface for candidate chunk reranking."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Name of the reranking model."""
        pass

    @abstractmethod
    async def rerank(
        self,
        query: str,
        chunks: list[ScoredChunk],
        top_k: int = 5,
    ) -> list[ScoredChunk]:
        """Score and reorder candidate chunks against the user query.

        Args:
            query: The user search query.
            chunks: Candidate chunks retrieved from vector store.
            top_k: Number of top reranked chunks to return.

        Returns:
            Reordered list of ScoredChunk with rerank_score populated.
        """
        pass
