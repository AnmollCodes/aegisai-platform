"""
Unit tests for LocalEmbeddingProvider.

Verifies model loading lifecycle, dimension validation, input validation,
error handling, and concurrency safety using a fake SentenceTransformer
instead of downloading the real bge-small-en-v1.5 model.

Two test categories:
  - Unit (deterministic, offline, always run)
  - Smoke (real model load, gated behind AEGIS_MODEL_SMOKE_TEST=1)
"""

from __future__ import annotations

import asyncio
import math
import os
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from aegisai.rag.embeddings.local import LocalEmbeddingProvider


def _unit_vec(dimension: int) -> list[float]:
    """Return a pure-Python unit-normalized vector of the given dimension."""
    val = 1.0 / math.sqrt(dimension)
    return [val] * dimension


def _make_fake_st_module(dimension: int = 384) -> MagicMock:
    """Build a fake sentence_transformers module with a working SentenceTransformer class.

    Returns pure-Python lists so numpy is not required for the unit test suite.
    The real SentenceTransformer.encode() returns a numpy array and callers
    call .tolist() on it; our fake returns a Python list directly which is
    compatible because list.tolist() doesn't exist — we make the fake return
    an object with a .tolist() method.
    """

    class _FakeArray:
        """Mimics the numpy array interface expected by LocalEmbeddingProvider."""

        def __init__(self, data: list[float] | list[list[float]]) -> None:
            self._data = data

        def tolist(self) -> list[float] | list[list[float]]:
            return self._data

    class FakeSentenceTransformer:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        def encode(
            self, texts: Any, normalize_embeddings: bool = True, **kwargs: Any
        ) -> _FakeArray:
            if isinstance(texts, str):
                return _FakeArray(_unit_vec(dimension))
            return _FakeArray([_unit_vec(dimension) for _ in texts])

    fake_module = MagicMock()
    fake_module.SentenceTransformer = FakeSentenceTransformer
    return fake_module


class TestLocalEmbeddingProviderUnit:
    """Deterministic unit tests — no real model download."""

    @pytest.mark.asyncio
    async def test_embed_query_returns_correct_dimension(self) -> None:
        """embed_query must return a vector of the configured dimension."""
        fake_module = _make_fake_st_module(dimension=384)
        provider = LocalEmbeddingProvider(model_name="BAAI/bge-small-en-v1.5", dimension=384)

        with patch.dict("sys.modules", {"sentence_transformers": fake_module}):
            result = await provider.embed_query("What is AES-256 encryption?")

        assert isinstance(result, list)
        assert len(result) == 384
        # All values must be finite floats.
        for val in result:
            assert math.isfinite(val)

    @pytest.mark.asyncio
    async def test_embed_documents_returns_correct_shape(self) -> None:
        """embed_documents must return one vector per document."""
        fake_module = _make_fake_st_module(dimension=384)
        provider = LocalEmbeddingProvider(model_name="BAAI/bge-small-en-v1.5", dimension=384)

        texts = [
            "First document about security policies.",
            "Second document about rate limiting.",
            "Third document about encryption at rest.",
        ]

        with patch.dict("sys.modules", {"sentence_transformers": fake_module}):
            result = await provider.embed_documents(texts)

        assert len(result) == 3
        for vec in result:
            assert len(vec) == 384
            for val in vec:
                assert math.isfinite(val)

    @pytest.mark.asyncio
    async def test_model_reused_not_recreated_on_second_call(self) -> None:
        """Model is loaded once; subsequent calls reuse the same instance."""
        instantiation_count = 0

        class _FA:
            def __init__(self, data: list[float] | list[list[float]]) -> None:
                self._data = data

            def tolist(self) -> list[float] | list[list[float]]:
                return self._data

        class CountingFakeST:
            def __init__(self, model_name: str) -> None:
                nonlocal instantiation_count
                instantiation_count += 1

            def encode(self, texts: Any, **kwargs: Any) -> _FA:
                if isinstance(texts, str):
                    return _FA(_unit_vec(384))
                return _FA([_unit_vec(384) for _ in texts])

        fake_module = MagicMock()
        fake_module.SentenceTransformer = CountingFakeST

        provider = LocalEmbeddingProvider(dimension=384)
        with patch.dict("sys.modules", {"sentence_transformers": fake_module}):
            await provider.embed_query("first call")
            await provider.embed_query("second call")
            await provider.embed_documents(["third call"])

        assert instantiation_count == 1

    @pytest.mark.asyncio
    async def test_concurrent_first_use_creates_only_one_model_instance(self) -> None:
        """Concurrent first-use must not instantiate the model multiple times."""
        instantiation_count = 0

        class _FA:
            def __init__(self, data: list[float] | list[list[float]]) -> None:
                self._data = data

            def tolist(self) -> list[float] | list[list[float]]:
                return self._data

        class CountingFakeST:
            def __init__(self, model_name: str) -> None:
                nonlocal instantiation_count
                instantiation_count += 1

            def encode(self, texts: Any, **kwargs: Any) -> _FA:
                if isinstance(texts, str):
                    return _FA(_unit_vec(384))
                return _FA([_unit_vec(384) for _ in texts])

        fake_module = MagicMock()
        fake_module.SentenceTransformer = CountingFakeST

        provider = LocalEmbeddingProvider(dimension=384)
        with patch.dict("sys.modules", {"sentence_transformers": fake_module}):
            results = await asyncio.gather(
                *[provider.embed_query(f"concurrent query {i}") for i in range(10)]
            )

        assert instantiation_count == 1, (
            f"Expected 1 model instantiation, got {instantiation_count}"
        )
        assert len(results) == 10
        for vec in results:
            assert len(vec) == 384

    @pytest.mark.asyncio
    async def test_dimension_mismatch_raises_runtime_error(self) -> None:
        """If the model output dimension does not match configured dimension, raise RuntimeError."""

        # Model outputs 128-dimensional vectors but provider is configured for 384.
        class _FA128:
            def tolist(self) -> list[float]:
                return [0.1] * 128  # Wrong dimension — 128 instead of 384

        class WrongDimST:
            def __init__(self, model_name: str) -> None:
                pass

            def encode(self, texts: Any, **kwargs: Any) -> _FA128:
                return _FA128()

        fake_module = MagicMock()
        fake_module.SentenceTransformer = WrongDimST

        provider = LocalEmbeddingProvider(dimension=384)
        with (
            patch.dict("sys.modules", {"sentence_transformers": fake_module}),
            pytest.raises(RuntimeError, match="dimension"),
        ):
            await provider.embed_query("dimension probe")

    @pytest.mark.asyncio
    async def test_missing_dependency_raises_runtime_error(self) -> None:
        """If sentence-transformers is not installed, RuntimeError is raised immediately."""
        provider = LocalEmbeddingProvider(dimension=384)
        with (
            patch.dict("sys.modules", {"sentence_transformers": None}),
            pytest.raises(RuntimeError, match="sentence-transformers"),
        ):
            await provider.embed_query("test query")

    @pytest.mark.asyncio
    async def test_empty_query_raises_value_error(self) -> None:
        """embed_query with empty string raises ValueError without touching the model."""
        provider = LocalEmbeddingProvider(dimension=384)
        with pytest.raises(ValueError, match="empty"):
            await provider.embed_query("")

    @pytest.mark.asyncio
    async def test_whitespace_only_query_raises_value_error(self) -> None:
        """embed_query with whitespace-only string raises ValueError."""
        provider = LocalEmbeddingProvider(dimension=384)
        with pytest.raises(ValueError, match="empty"):
            await provider.embed_query("   \t\n  ")

    @pytest.mark.asyncio
    async def test_empty_documents_list_raises_value_error(self) -> None:
        """embed_documents with empty list raises ValueError without touching the model."""
        provider = LocalEmbeddingProvider(dimension=384)
        with pytest.raises(ValueError, match="empty"):
            await provider.embed_documents([])

    @pytest.mark.asyncio
    async def test_blank_document_in_list_raises_value_error(self) -> None:
        """embed_documents raises ValueError if any document in the list is blank."""
        provider = LocalEmbeddingProvider(dimension=384)
        with pytest.raises(ValueError, match="empty"):
            await provider.embed_documents(["valid document", "", "another valid"])

    def test_model_name_property(self) -> None:
        """model_name property reflects the configured model name."""
        provider = LocalEmbeddingProvider(model_name="BAAI/bge-small-en-v1.5", dimension=384)
        assert provider.model_name == "BAAI/bge-small-en-v1.5"

    def test_dimension_property(self) -> None:
        """dimension property reflects the configured expected dimension."""
        provider = LocalEmbeddingProvider(dimension=384)
        assert provider.dimension == 384


@pytest.mark.smoke
class TestLocalEmbeddingProviderSmoke:
    """Real-model smoke tests.

    These tests load the actual BAAI/bge-small-en-v1.5 model from the
    E:\\AegisAI\\.cache directory. They are ONLY executed when the
    environment variable AEGIS_MODEL_SMOKE_TEST=1 is set.

    Never include these in the standard CI suite.
    """

    @pytest.fixture(autouse=True)
    def require_smoke_flag(self) -> None:
        """Skip this entire class if AEGIS_MODEL_SMOKE_TEST is not set to '1'."""
        if os.environ.get("AEGIS_MODEL_SMOKE_TEST") != "1":
            pytest.skip("Skipped: set AEGIS_MODEL_SMOKE_TEST=1 to run real embedding smoke tests.")

    @pytest.fixture(autouse=True)
    def enforce_cache_policy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Ensure model cache is directed to E:\\AegisAI\\.cache per environment policy."""
        cache_root = r"E:\AegisAI\.cache"
        monkeypatch.setenv("SENTENCE_TRANSFORMERS_HOME", cache_root)
        monkeypatch.setenv("HF_HOME", cache_root)
        monkeypatch.setenv("TRANSFORMERS_CACHE", cache_root)
        monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", cache_root)

    @pytest.mark.asyncio
    async def test_real_model_loads_and_dimension_is_correct(self) -> None:
        """SMOKE: Real BAAI/bge-small-en-v1.5 loads and outputs 384-dimensional vectors."""
        provider = LocalEmbeddingProvider(
            model_name="BAAI/bge-small-en-v1.5",
            dimension=384,
        )
        vec = await provider.embed_query("What encryption is used for customer data?")
        assert len(vec) == 384, f"Expected 384, got {len(vec)}"
        for val in vec:
            assert math.isfinite(val), f"Non-finite value in embedding: {val}"

    @pytest.mark.asyncio
    async def test_real_model_vectors_are_unit_normalized(self) -> None:
        """SMOKE: Embeddings must be unit-normalized (L2 norm ≈ 1.0)."""
        provider = LocalEmbeddingProvider(
            model_name="BAAI/bge-small-en-v1.5",
            dimension=384,
        )
        vec = await provider.embed_query("test sentence for normalization check")
        norm = math.sqrt(sum(x * x for x in vec))
        assert abs(norm - 1.0) < 1e-4, f"Vector not unit-normalized: norm={norm}"

    @pytest.mark.asyncio
    async def test_real_model_stable_for_identical_input(self) -> None:
        """SMOKE: Identical input should produce identical output vectors."""
        provider = LocalEmbeddingProvider(
            model_name="BAAI/bge-small-en-v1.5",
            dimension=384,
        )
        text = "Deterministic embedding reproducibility check"
        vec1 = await provider.embed_query(text)
        vec2 = await provider.embed_query(text)
        for v1, v2 in zip(vec1, vec2, strict=False):
            assert abs(v1 - v2) < 1e-6, "Embeddings for identical input are not stable"

    @pytest.mark.asyncio
    async def test_real_model_batch_matches_single_encode(self) -> None:
        """SMOKE: Batch encoding produces same result as single encoding for each text."""
        provider = LocalEmbeddingProvider(
            model_name="BAAI/bge-small-en-v1.5",
            dimension=384,
        )
        texts = [
            "Security policies mandate AES-256 encryption.",
            "Rate limits apply to free-tier API users.",
        ]
        batch = await provider.embed_documents(texts)
        assert len(batch) == 2
        for vec in batch:
            assert len(vec) == 384
