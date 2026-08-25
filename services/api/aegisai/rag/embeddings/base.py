"""
AegisAI — Embedding Provider Abstract Base Class

Defines the interface for embedding queries and documents into dense vector spaces.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    """Abstract interface for generating dense vector embeddings."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Name/identifier of the embedding model."""
        pass

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Vector dimensionality (e.g. 384 for bge-small-en-v1.5)."""
        pass

    @abstractmethod
    async def embed_query(self, text: str) -> list[float]:
        """Generate vector embedding for a search query.

        Args:
            text: Query string.

        Returns:
            Unit-normalized float vector.
        """
        pass

    @abstractmethod
    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate vector embeddings for a batch of document texts.

        Args:
            texts: List of document strings.

        Returns:
            List of unit-normalized float vectors.
        """
        pass
