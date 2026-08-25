"""
AegisAI — Cross-Encoder Reranker

Executes cross-encoder scoring (e.g. BAAI/bge-reranker-v2-m3) to compute
deep query-passage semantic relevance scores.

Design decisions:
- Lazy model loading with asyncio.Lock prevents duplicate initialization under
  concurrent first-use requests.
- A bounded ThreadPoolExecutor (max_workers=4) keeps inference off the async
  event loop without creating an unbounded thread per request.
- Silent degradation is explicitly disallowed unless `allow_heuristic_fallback`
  is set to True. Falling from cross-encoder to heuristic scoring without
  explicit permission would violate the no-silent-AI-degradation principle.
- All rerank calls emit structured telemetry (provider, fallback_used,
  latency_ms, candidate_count, result_count, failure_reason).
"""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from aegisai.logging import get_logger
from aegisai.rag.reranking.base import Reranker
from aegisai.rag.types import ScoredChunk

logger = get_logger(__name__)


class CrossEncoderReranker(Reranker):
    """Cross-encoder reranker with controlled model loading and explicit fallback semantics.

    In production:
      - The configured cross-encoder model is loaded lazily on first use.
      - If the model cannot be loaded and `allow_heuristic_fallback` is False,
        a RuntimeError is raised. This surfaces the configuration problem
        instead of silently returning weaker results.
      - If `allow_heuristic_fallback` is True (e.g. dev/offline), a structured
        warning is emitted and word-overlap scoring is used as a fallback.

    The heuristic provider (`rag_reranker_provider='heuristic'`) is the
    explicit offline mode and never attempts to load a model.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        allow_heuristic_fallback: bool = False,
        max_workers: int = 4,
    ) -> None:
        """Initialise the reranker.

        Args:
            model_name: HuggingFace model ID for CrossEncoder.
            allow_heuristic_fallback: If True, falls back to word-overlap scoring
                when model loading fails. Must be explicitly enabled.
            max_workers: Maximum worker threads in the inference executor pool.
        """
        self._model_name = model_name
        self._allow_heuristic_fallback = allow_heuristic_fallback
        self._model: Any | None = None
        self._using_heuristic_fallback: bool = False
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="reranker")
        self._closed: bool = False
        # Stores the failure reason if model load failed.
        self._load_failure_reason: str | None = None
        self._load_lock: asyncio.Lock = asyncio.Lock()

    @property
    def model_name(self) -> str:
        """Name of the configured reranking model."""
        return self._model_name

    @property
    def is_using_fallback(self) -> bool:
        """True if the heuristic fallback is active due to a model load failure."""
        return self._using_heuristic_fallback

    async def _ensure_model_loaded(self) -> bool:
        """Load the cross-encoder model on first use, with concurrency safety.

        Uses asyncio.Lock so that under simultaneous first requests only one
        coroutine actually loads the model; others wait and then reuse it.

        Returns:
            True if the real model is now loaded.
            False if load failed and fallback is allowed.

        Raises:
            RuntimeError: If the model cannot be loaded and fallback is not
                permitted. This is the intended production behaviour.
        """
        # Fast path: already resolved (model loaded or fallback decided).
        if self._model is not None or self._using_heuristic_fallback:
            return self._model is not None

        async with self._load_lock:
            # Re-check after acquiring lock — another coroutine may have loaded
            # the model while we were waiting.
            if self._model is not None or self._using_heuristic_fallback:
                return self._model is not None

            load_start = time.perf_counter()
            try:
                from sentence_transformers import CrossEncoder

                # Model loading is synchronous and potentially slow (600 MB+).
                # Run in the bounded executor so the event loop stays responsive.
                loop = asyncio.get_running_loop()
                model = await loop.run_in_executor(
                    self._executor,
                    lambda: CrossEncoder(self._model_name),
                )
                self._model = model
                load_ms = int((time.perf_counter() - load_start) * 1000)
                logger.info(
                    "cross_encoder_model_loaded",
                    model_name=self._model_name,
                    load_duration_ms=load_ms,
                )
                return True

            except Exception as exc:
                load_ms = int((time.perf_counter() - load_start) * 1000)
                failure_reason = f"{type(exc).__name__}: {exc}"
                self._load_failure_reason = failure_reason

                if self._allow_heuristic_fallback:
                    self._using_heuristic_fallback = True
                    logger.warning(
                        "cross_encoder_load_failed_falling_back_to_heuristic",
                        model_name=self._model_name,
                        failure_reason=failure_reason,
                        load_duration_ms=load_ms,
                        reranker_provider="heuristic",
                        reranker_fallback_used=True,
                    )
                    return False

                logger.error(
                    "cross_encoder_load_failed_no_fallback_allowed",
                    model_name=self._model_name,
                    failure_reason=failure_reason,
                    load_duration_ms=load_ms,
                )
                msg = (
                    f"CrossEncoder model '{self._model_name}' could not be loaded "
                    f"and rag_reranker_allow_heuristic_fallback=False. "
                    f"Failure: {failure_reason}"
                )
                raise RuntimeError(msg) from exc

    def _heuristic_score(self, query: str, passage: str, base_score: float) -> float:
        """Word-overlap heuristic reranking score.

        Calculates fraction of query words present in the passage text.
        Combined score = 60% word overlap + 40% initial retrieval score.

        Args:
            query: User search query.
            passage: Candidate passage text.
            base_score: Initial score from retrieval (vector/hybrid).

        Returns:
            Combined relevance score in [0, 1].
        """
        q_words = set(query.lower().split())
        p_words = set(passage.lower().split())
        if not q_words or not p_words:
            return base_score
        overlap = len(q_words.intersection(p_words))
        coverage = overlap / len(q_words)
        return round(0.6 * coverage + 0.4 * base_score, 4)

    async def close(self) -> None:
        """Shut down the inference executor pool."""
        if not self._closed:
            self._closed = True
            self._executor.shutdown(wait=False)

    async def rerank(
        self,
        query: str,
        chunks: list[ScoredChunk],
        top_k: int = 5,
    ) -> list[ScoredChunk]:
        """Score and reorder chunks using the cross-encoder model.

        Args:
            query: User search query.
            chunks: Retrieved candidate chunks to rerank.
            top_k: Maximum number of results to return.

        Returns:
            Reordered ScoredChunk list with rerank_score and final_score updated.
        """
        if not chunks:
            return []

        start_time = time.perf_counter()
        model_loaded = await self._ensure_model_loaded()

        if model_loaded and self._model is not None:
            # Real cross-encoder path.
            loaded_model = self._model
            pairs = [(query, c.content) for c in chunks]
            loop = asyncio.get_running_loop()
            scores: list[float] = await loop.run_in_executor(
                self._executor,
                lambda: [float(s) for s in loaded_model.predict(pairs)],
            )
            scored_chunks: list[ScoredChunk] = []
            for chunk, score in zip(chunks, scores, strict=False):
                copy = chunk.model_copy()
                copy.rerank_score = score
                copy.final_score = score
                scored_chunks.append(copy)
            active_provider = "cross_encoder"
            fallback_used = False
        else:
            # Heuristic fallback path (only reached when explicitly permitted).
            scored_chunks = []
            for chunk in chunks:
                copy = chunk.model_copy()
                score = self._heuristic_score(query, copy.content, copy.final_score)
                copy.rerank_score = score
                copy.final_score = score
                scored_chunks.append(copy)
            active_provider = "heuristic"
            fallback_used = True

        scored_chunks.sort(key=lambda x: x.final_score, reverse=True)
        results = scored_chunks[:top_k]

        latency_ms = int((time.perf_counter() - start_time) * 1000)
        logger.info(
            "reranker_inference_completed",
            reranker_model=self._model_name,
            reranker_provider=active_provider,
            reranker_fallback_used=fallback_used,
            candidate_count=len(chunks),
            result_count=len(results),
            latency_ms=latency_ms,
        )

        return results
