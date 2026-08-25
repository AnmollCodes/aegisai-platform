"""
AegisAI — Pass-Through Identity Reranker

Returns candidate chunks sorted by their initial retrieval score without running a heavy model.
"""

from __future__ import annotations

from aegisai.rag.reranking.base import Reranker
from aegisai.rag.types import ScoredChunk


class PassThroughReranker(Reranker):
    """Identity reranker that preserves the vector/hybrid retrieval ranking."""

    @property
    def model_name(self) -> str:
        return "passthrough"

    async def rerank(
        self,
        query: str,
        chunks: list[ScoredChunk],
        top_k: int = 5,
    ) -> list[ScoredChunk]:
        # Preserve existing order, truncate to top_k
        results = [c.model_copy() for c in chunks[:top_k]]
        for c in results:
            c.rerank_score = c.final_score
        return results
