r"""
AegisAI — Local Transformer Embedding Provider

Loads and executes local HuggingFace/SentenceTransformer models
(e.g. BAAI/bge-small-en-v1.5).

Design decisions:
- Lazy model loading with asyncio.Lock prevents duplicate initialization under
  concurrent first-use requests.
- A bounded ThreadPoolExecutor (max_workers=2) keeps the encoding off the async
  event loop without creating an unbounded thread per request. Embedding is
  typically faster than cross-encoder inference so 2 workers is sufficient.
- Model load failure raises immediately with a clear message. There is no silent
  fallback for embeddings — a misconfigured embedding provider invalidates the
  entire vector space and must be surfaced as a hard error.
- Output dimension is validated on first successful load to catch model/config
  mismatches early.
- Cache location is controlled via the SENTENCE_TRANSFORMERS_HOME environment
  variable which must be set to E:\AegisAI\.cache before this module is imported.
  The factory and smoke tests enforce this policy.
"""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from aegisai.logging import get_logger
from aegisai.rag.embeddings.base import EmbeddingProvider

logger = get_logger(__name__)


class LocalEmbeddingProvider(EmbeddingProvider):
    """Local embedding generator using SentenceTransformers.

    Model is loaded once (lazily) on first embed call. Subsequent calls
    reuse the same in-memory model instance. Concurrent first-use requests
    are serialised through asyncio.Lock to prevent duplicate load.

    Raises:
        RuntimeError: If sentence-transformers is not installed.
        RuntimeError: If the model fails to load.
        RuntimeError: If the loaded model's output dimension does not match
            the configured expected dimension.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        dimension: int = 384,
        max_workers: int = 2,
    ) -> None:
        """Initialise the local embedding provider.

        Args:
            model_name: HuggingFace model ID (e.g. BAAI/bge-small-en-v1.5).
            dimension: Expected output vector dimension. Validated after load.
            max_workers: Maximum worker threads in the embedding executor pool.
        """
        self._model_name = model_name
        self._dimension = dimension
        self._model: Any = None
        self._load_lock: asyncio.Lock = asyncio.Lock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="embedder")
        self._closed: bool = False

    async def close(self) -> None:
        """Shut down the embedding executor pool."""
        if not self._closed:
            self._closed = True
            self._executor.shutdown(wait=False)

    @property
    def model_name(self) -> str:
        """HuggingFace model ID of the loaded embedding model."""
        return self._model_name

    @property
    def dimension(self) -> int:
        """Expected and validated output vector dimensionality."""
        return self._dimension

    async def _ensure_model_loaded(self) -> Any:
        """Load the SentenceTransformer model on first call, with concurrency safety.

        Uses asyncio.Lock so that under simultaneous first requests only one
        coroutine actually loads the model; others wait and then reuse it.

        Returns:
            The loaded SentenceTransformer model instance.

        Raises:
            RuntimeError: If sentence-transformers is not installed or if the
                model fails to load or if the output dimension is wrong.
        """
        # Fast path: already loaded.
        if self._model is not None:
            return self._model

        async with self._load_lock:
            # Re-check after acquiring lock — another coroutine may have loaded
            # the model while we were waiting.
            if self._model is not None:
                return self._model

            load_start = time.perf_counter()
            try:
                from sentence_transformers import (
                    SentenceTransformer,
                )
            except ImportError as exc:
                msg = (
                    "sentence-transformers is not installed. "
                    "Install it with `pip install sentence-transformers` or "
                    "use TestEmbeddingProvider for testing."
                )
                logger.error(
                    "embedding_provider_dependency_missing",
                    model_name=self._model_name,
                    missing_package="sentence-transformers",
                )
                raise RuntimeError(msg) from exc

            try:
                loop = asyncio.get_running_loop()
                model = await loop.run_in_executor(
                    self._executor,
                    lambda: SentenceTransformer(self._model_name),
                )
            except Exception as exc:
                load_ms = int((time.perf_counter() - load_start) * 1000)
                failure_reason = f"{type(exc).__name__}: {exc}"
                logger.error(
                    "embedding_model_load_failed",
                    model_name=self._model_name,
                    failure_reason=failure_reason,
                    load_duration_ms=load_ms,
                )
                msg = f"Failed to load embedding model '{self._model_name}': {failure_reason}"
                raise RuntimeError(msg) from exc

            # Dimension validation: encode a single test token and check shape.
            try:
                test_vec: list[float] = await asyncio.get_running_loop().run_in_executor(
                    self._executor,
                    lambda: model.encode("test", normalize_embeddings=True).tolist(),
                )
            except Exception as exc:
                msg = f"Embedding model '{self._model_name}' failed dimension probe: {exc}"
                raise RuntimeError(msg) from exc

            actual_dim = len(test_vec)
            if actual_dim != self._dimension:
                msg = (
                    f"Embedding model '{self._model_name}' output dimension "
                    f"({actual_dim}) does not match configured dimension "
                    f"({self._dimension}). Update rag_embedding_dimension in settings."
                )
                logger.error(
                    "embedding_dimension_mismatch",
                    model_name=self._model_name,
                    actual_dimension=actual_dim,
                    expected_dimension=self._dimension,
                )
                raise RuntimeError(msg)

            load_ms = int((time.perf_counter() - load_start) * 1000)
            logger.info(
                "embedding_model_loaded",
                model_name=self._model_name,
                dimension=actual_dim,
                load_duration_ms=load_ms,
            )
            self._model = model
            return self._model

    async def embed_query(self, text: str) -> list[float]:
        """Generate a dense embedding for a search query.

        BGE models perform best with an instruction prefix for queries.
        Document embeddings do NOT use this prefix.

        Args:
            text: Raw query string.

        Returns:
            Unit-normalized float vector of length `dimension`.

        Raises:
            RuntimeError: If the model cannot be loaded.
            ValueError: If text is empty.
        """
        if not text or not text.strip():
            msg = "embed_query received empty or whitespace-only text."
            raise ValueError(msg)

        model = await self._ensure_model_loaded()
        # BGE instruction prefix improves retrieval quality for queries.
        query_text = f"Represent this sentence for searching relevant passages: {text}"
        loop = asyncio.get_running_loop()
        embedding: list[float] = await loop.run_in_executor(
            self._executor,
            lambda: model.encode(query_text, normalize_embeddings=True).tolist(),
        )
        return list(embedding)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate dense embeddings for a batch of document texts.

        Args:
            texts: List of document strings. Empty texts raise ValueError.

        Returns:
            List of unit-normalized float vectors, each of length `dimension`.

        Raises:
            RuntimeError: If the model cannot be loaded.
            ValueError: If `texts` is empty or any element is blank.
        """
        if not texts:
            msg = "embed_documents received an empty list."
            raise ValueError(msg)

        for i, t in enumerate(texts):
            if not t or not t.strip():
                msg = f"embed_documents received empty text at index {i}."
                raise ValueError(msg)

        model = await self._ensure_model_loaded()
        loop = asyncio.get_running_loop()
        embeddings: list[list[float]] = await loop.run_in_executor(
            self._executor,
            lambda: model.encode(
                texts, normalize_embeddings=True, show_progress_bar=False
            ).tolist(),
        )
        return [list(e) for e in embeddings]
