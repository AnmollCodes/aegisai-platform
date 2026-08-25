"""
AegisAI — Heuristic Word-Overlap Reranker

An explicit, offline reranker that uses query/passage word-overlap scoring
rather than a neural cross-encoder model.

When to use:
- Development without GPU or model cache (RAG_RERANKER_PROVIDER=heuristic)
- CI/CD pipelines where model downloads are prohibited
- Performance benchmarking of retrieval independent of reranker quality

This reranker is NOT a fallback — it is a deliberately configured mode.
When this class is instantiated you get exactly what is configured.
There is no surprise downgrade from a neural model.

Scoring formula:
    coverage = |query_words ∩ passage_words| / |query_words|
    score = 0.6 × coverage + 0.4 × initial_retrieval_score
"""

from __future__ import annotations

import time

from aegisai.logging import get_logger
from aegisai.rag.reranking.base import Reranker
from aegisai.rag.types import ScoredChunk

logger = get_logger(__name__)


class HeuristicReranker(Reranker):
    """Word-overlap heuristic reranker for offline / no-model environments.

    Explicitly configured offline mode. Emits telemetry making it clear that
    heuristic scoring is in use so operators are never surprised.
    """

    @property
    def model_name(self) -> str:
        """Identifier for this reranker — always 'heuristic'."""
        return "heuristic"

    def _score(self, query: str, passage: str, base_score: float) -> float:
        """Compute word-overlap heuristic score.

        Coverage = fraction of query words found in passage.
        Combined score = 60% coverage + 40% initial retrieval score.

        Args:
            query: User search query.
            passage: Candidate passage text.
            base_score: Initial retrieval score (vector or hybrid).

        Returns:
            Combined heuristic relevance score in [0, 1].
        """
        q_words = set(query.lower().split())
        p_words = set(passage.lower().split())
        if not q_words or not p_words:
            return base_score
        overlap = len(q_words.intersection(p_words))
        coverage = overlap / len(q_words)
        return round(0.6 * coverage + 0.4 * base_score, 4)

    async def rerank(
        self,
        query: str,
        chunks: list[ScoredChunk],
        top_k: int = 5,
    ) -> list[ScoredChunk]:
        """Score and reorder chunks using word-overlap heuristic.

        Emits structured telemetry on every call to make the offline mode
        visible in logs.

        Args:
            query: User search query.
            chunks: Candidate chunks from vector/hybrid retrieval.
            top_k: Maximum number of results to return.

        Returns:
            Reordered ScoredChunk list with rerank_score and final_score updated.
        """
        if not chunks:
            return []

        start_time = time.perf_counter()
        scored: list[ScoredChunk] = []
        for chunk in chunks:
            copy = chunk.model_copy()
            score = self._score(query, copy.content, copy.final_score)
            copy.rerank_score = score
            copy.final_score = score
            scored.append(copy)

        scored.sort(key=lambda x: x.final_score, reverse=True)
        results = scored[:top_k]

        latency_ms = int((time.perf_counter() - start_time) * 1000)
        logger.info(
            "reranker_inference_completed",
            reranker_model="heuristic",
            reranker_provider="heuristic",
            reranker_fallback_used=False,  # This IS the intended provider — not a fallback.
            candidate_count=len(chunks),
            result_count=len(results),
            latency_ms=latency_ms,
        )

        return results
