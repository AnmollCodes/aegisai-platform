"""
Unit tests for CrossEncoderReranker.

Verifies lifecycle control, fallback semantics, concurrency safety, telemetry,
and event-loop safety using a fake model object instead of downloading the real
cross-encoder. Tests that claim to verify model loading use real class mechanics
(lock, lazy init, error paths) with a controlled fake model dependency.

Two test categories:
  - Unit (deterministic, offline, always run)
  - Smoke (real model load, gated behind AEGIS_MODEL_SMOKE_TEST=1)
"""

from __future__ import annotations

import asyncio
import os
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from aegisai.rag.reranking.cross_encoder import CrossEncoderReranker
from aegisai.rag.types import ScoredChunk


def _make_chunks(n: int = 3) -> list[ScoredChunk]:
    """Build a list of synthetic ScoredChunk objects for rerank input."""
    return [
        ScoredChunk(
            chunk_id=f"c{i}",
            document_id="doc1",
            document_title="Test Doc",
            chunk_index=i,
            content=f"Content passage number {i} about security encryption policies.",
            final_score=float(n - i) / n,  # descending initial scores
        )
        for i in range(n)
    ]


class TestCrossEncoderRerankerUnit:
    """Deterministic unit tests — no real model download."""

    @pytest.mark.asyncio
    async def test_empty_candidates_returns_empty(self) -> None:
        """rerank() with empty input must return an empty list without touching the model."""
        reranker = CrossEncoderReranker(allow_heuristic_fallback=True)
        result = await reranker.rerank("query", [], top_k=5)
        assert result == []

    @pytest.mark.asyncio
    async def test_heuristic_fallback_when_sentence_transformers_absent(self) -> None:
        """When sentence-transformers is missing and fallback is allowed, heuristic is used."""
        reranker = CrossEncoderReranker(
            model_name="BAAI/bge-reranker-v2-m3",
            allow_heuristic_fallback=True,
        )
        chunks = _make_chunks(3)
        # Patch away sentence_transformers so the import always fails.
        with patch.dict("sys.modules", {"sentence_transformers": None}):
            result = await reranker.rerank("encryption policies", chunks, top_k=3)

        assert len(result) <= 3
        assert reranker.is_using_fallback is True
        # All chunks must have rerank_score set (not None).
        for chunk in result:
            assert chunk.rerank_score is not None

    @pytest.mark.asyncio
    async def test_no_fallback_allowed_raises_on_missing_dependency(self) -> None:
        """When sentence-transformers is missing and fallback disallowed, raise RuntimeError."""
        reranker = CrossEncoderReranker(
            model_name="BAAI/bge-reranker-v2-m3",
            allow_heuristic_fallback=False,
        )
        chunks = _make_chunks(2)
        with (
            patch.dict("sys.modules", {"sentence_transformers": None}),
            pytest.raises(RuntimeError, match="could not be loaded"),
        ):
            await reranker.rerank("test query", chunks, top_k=2)

    @pytest.mark.asyncio
    async def test_real_model_used_when_available(self) -> None:
        """When a fake CrossEncoder is injected, the real model path is exercised."""
        # Create a fake CrossEncoder class whose predict() returns known scores.
        fake_scores = [0.9, 0.3, 0.6]

        class FakeCrossEncoder:
            def predict(self, pairs: list[Any]) -> list[float]:
                return fake_scores[: len(pairs)]

        fake_module = MagicMock()
        fake_module.CrossEncoder = lambda model_name: FakeCrossEncoder()

        reranker = CrossEncoderReranker(allow_heuristic_fallback=False)
        chunks = _make_chunks(3)

        with patch.dict("sys.modules", {"sentence_transformers": fake_module}):
            result = await reranker.rerank("encryption query", chunks, top_k=3)

        # Results must be sorted descending by the fake scores.
        assert len(result) == 3
        assert result[0].rerank_score == 0.9
        assert result[1].rerank_score == 0.6
        assert result[2].rerank_score == 0.3
        assert reranker.is_using_fallback is False

    @pytest.mark.asyncio
    async def test_model_is_reused_not_recreated_on_second_call(self) -> None:
        """The model object is loaded once; subsequent calls reuse the same instance."""
        instantiation_count = 0

        class FakeCrossEncoder:
            def predict(self, pairs: list[Any]) -> list[float]:
                return [0.5] * len(pairs)

        def fake_factory(model_name: str) -> FakeCrossEncoder:
            nonlocal instantiation_count
            instantiation_count += 1
            return FakeCrossEncoder()

        fake_module = MagicMock()
        fake_module.CrossEncoder = fake_factory

        reranker = CrossEncoderReranker(allow_heuristic_fallback=False)
        chunks = _make_chunks(2)

        with patch.dict("sys.modules", {"sentence_transformers": fake_module}):
            await reranker.rerank("query one", chunks, top_k=2)
            await reranker.rerank("query two", chunks, top_k=2)
            await reranker.rerank("query three", chunks, top_k=2)

        # Model factory must have been called exactly once.
        assert instantiation_count == 1

    @pytest.mark.asyncio
    async def test_concurrent_first_use_creates_only_one_model_instance(self) -> None:
        """Concurrent first-use requests must not create multiple model instances."""
        instantiation_count = 0

        class FakeCrossEncoder:
            def predict(self, pairs: list[Any]) -> list[float]:
                return [0.5] * len(pairs)

        def fake_factory(model_name: str) -> FakeCrossEncoder:
            nonlocal instantiation_count
            instantiation_count += 1
            return FakeCrossEncoder()

        fake_module = MagicMock()
        fake_module.CrossEncoder = fake_factory

        reranker = CrossEncoderReranker(allow_heuristic_fallback=False)
        chunks = _make_chunks(2)

        with patch.dict("sys.modules", {"sentence_transformers": fake_module}):
            # Fire 10 simultaneous rerank calls with no prior model load.
            results = await asyncio.gather(
                *[reranker.rerank(f"query {i}", chunks, top_k=2) for i in range(10)]
            )

        assert instantiation_count == 1, (
            f"Expected exactly 1 model instantiation, got {instantiation_count}"
        )
        assert len(results) == 10
        for result in results:
            assert len(result) == 2

    @pytest.mark.asyncio
    async def test_top_k_limits_output(self) -> None:
        """rerank() must return at most top_k results."""
        fake_module = MagicMock()
        fake_module.CrossEncoder = lambda name: MagicMock(
            predict=lambda pairs: [float(i) for i in range(len(pairs))]
        )
        reranker = CrossEncoderReranker(allow_heuristic_fallback=False)
        chunks = _make_chunks(10)

        with patch.dict("sys.modules", {"sentence_transformers": fake_module}):
            result = await reranker.rerank("query", chunks, top_k=3)

        assert len(result) == 3

    @pytest.mark.asyncio
    async def test_heuristic_path_scores_reflect_query_overlap(self) -> None:
        """Heuristic scores should be higher for passages that overlap with the query."""
        reranker = CrossEncoderReranker(
            allow_heuristic_fallback=True,
        )
        chunks = [
            ScoredChunk(
                chunk_id="c1",
                document_id="doc1",
                document_title="Doc",
                chunk_index=0,
                content="AES-256 encryption policy for customer data at rest",
                final_score=0.5,
            ),
            ScoredChunk(
                chunk_id="c2",
                document_id="doc2",
                document_title="Doc",
                chunk_index=0,
                content="Quarterly financial results for investor relations",
                final_score=0.5,
            ),
        ]

        with patch.dict("sys.modules", {"sentence_transformers": None}):
            result = await reranker.rerank("AES-256 encryption policy", chunks, top_k=2)

        # Chunk about encryption should rank above financial chunk.
        assert result[0].chunk_id == "c1"
        assert result[0].rerank_score is not None

    @pytest.mark.asyncio
    async def test_fallback_telemetry_marked_in_result(self) -> None:
        """After a fallback, is_using_fallback must return True."""
        reranker = CrossEncoderReranker(allow_heuristic_fallback=True)
        chunks = _make_chunks(2)
        with patch.dict("sys.modules", {"sentence_transformers": None}):
            await reranker.rerank("query", chunks, top_k=2)
        assert reranker.is_using_fallback is True

    @pytest.mark.asyncio
    async def test_no_fallback_telemetry_when_real_model_used(self) -> None:
        """After a successful real model load, is_using_fallback must remain False."""
        fake_module = MagicMock()
        fake_module.CrossEncoder = lambda name: MagicMock(predict=lambda pairs: [0.5] * len(pairs))
        reranker = CrossEncoderReranker(allow_heuristic_fallback=False)
        chunks = _make_chunks(2)
        with patch.dict("sys.modules", {"sentence_transformers": fake_module}):
            await reranker.rerank("query", chunks, top_k=2)
        assert reranker.is_using_fallback is False


@pytest.mark.smoke
class TestCrossEncoderRerankerSmoke:
    """Real-model smoke tests.

    These tests load the actual BAAI/bge-reranker-v2-m3 model from the
    E:\\AegisAI\\.cache directory. They are ONLY executed when the
    environment variable AEGIS_MODEL_SMOKE_TEST=1 is set.

    Never include these in the standard CI suite.
    """

    @pytest.fixture(autouse=True)
    def require_smoke_flag(self) -> None:
        """Skip this entire class if AEGIS_MODEL_SMOKE_TEST is not set to '1'."""
        if os.environ.get("AEGIS_MODEL_SMOKE_TEST") != "1":
            pytest.skip(
                "Skipped: set AEGIS_MODEL_SMOKE_TEST=1 to run real cross-encoder smoke tests."
            )

    @pytest.mark.asyncio
    async def test_real_cross_encoder_loads_and_scores(self) -> None:
        """SMOKE: Real BAAI/bge-reranker-v2-m3 loads and produces meaningful scores."""
        reranker = CrossEncoderReranker(
            model_name="BAAI/bge-reranker-v2-m3",
            allow_heuristic_fallback=False,
        )

        relevant_chunk = ScoredChunk(
            chunk_id="c1",
            document_id="doc1",
            document_title="Security Policy",
            chunk_index=0,
            content="Customer data is encrypted at rest using AES-256-GCM.",
            final_score=0.9,
        )
        irrelevant_chunk = ScoredChunk(
            chunk_id="c2",
            document_id="doc2",
            document_title="HR Policy",
            chunk_index=0,
            content="Employee vacation accrual rules for annual leave balance.",
            final_score=0.85,
        )

        result = await reranker.rerank(
            "What encryption is used for customer data?",
            [relevant_chunk, irrelevant_chunk],
            top_k=2,
        )

        assert len(result) == 2
        # The relevant chunk should rank first after real cross-encoder scoring.
        assert result[0].chunk_id == "c1", (
            f"Expected relevant chunk first, got chunk_id={result[0].chunk_id}"
        )
        # Scores must be real floats (not None).
        for chunk in result:
            assert chunk.rerank_score is not None
            assert isinstance(chunk.rerank_score, float)

        assert reranker.is_using_fallback is False
