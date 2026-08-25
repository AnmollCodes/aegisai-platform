"""
AegisAI — Deterministic Test Embedding Provider

Generates reproducible 384-dimensional unit-normalized vectors using
token hashing. Similar texts produce high cosine similarity.
Runs entirely in-memory with zero network or GPU dependencies.
"""

from __future__ import annotations

import hashlib
import math

from aegisai.rag.embeddings.base import EmbeddingProvider


class TestEmbeddingProvider(EmbeddingProvider):
    """Deterministic embedding generator for testing and CI."""

    __test__ = False  # Prevent pytest from treating this as a test class

    def __init__(self, dimension: int = 384, model_name: str = "test-bge-small-en-v1.5") -> None:
        self._dimension = dimension
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def _hash_to_vector(self, text: str) -> list[float]:
        """Convert text into a deterministic normalized vector."""
        words = text.lower().split()
        if not words:
            # Return zero-like unit vector along axis 0
            v = [0.0] * self._dimension
            v[0] = 1.0
            return v

        vec = [0.0] * self._dimension

        # Bag-of-words / n-gram hashed feature projection
        for i, word in enumerate(words):
            # Primary word hash
            h1 = int(hashlib.sha256(word.encode("utf-8")).hexdigest(), 16)
            idx1 = h1 % self._dimension
            weight1 = 1.0 / math.sqrt(i + 1.0)
            vec[idx1] += weight1

            # Bigram hash for semantic context
            if i > 0:
                bigram = f"{words[i - 1]}_{word}"
                h2 = int(hashlib.sha256(bigram.encode("utf-8")).hexdigest(), 16)
                idx2 = h2 % self._dimension
                vec[idx2] += 1.5

        # L2 Unit normalize
        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0.0:
            vec = [x / norm for x in vec]
        else:
            vec[0] = 1.0

        return vec

    async def embed_query(self, text: str) -> list[float]:
        return self._hash_to_vector(text)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._hash_to_vector(t) for t in texts]
