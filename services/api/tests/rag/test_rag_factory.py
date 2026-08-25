"""
Unit tests for RAG factory provider selection logic.

Verifies that:
- TestEmbeddingProvider cannot be selected when app_env='production'.
- The factory fails clearly on unknown provider names.
- Reranker provider selection is correctly wired to config.
- The factory is stateless (creates a new pipeline on each call).
"""

from __future__ import annotations

import pytest

from aegisai.config import Settings


def _make_settings(**overrides: object) -> Settings:
    """Build a Settings instance with test-safe defaults and optional overrides."""
    base: dict[str, object] = {
        "app_env": "development",
        "openrouter_api_key": "test-key",
        "database_url": "postgresql+asyncpg://user:pass@localhost/db",
        "secret_key": "test-secret-key-for-testing-only",
        "rag_vector_store": "memory",
        "rag_embedding_provider": "test",
        "rag_embedding_dimension": 384,
        "rag_reranker_provider": "heuristic",
        "rag_reranker_allow_heuristic_fallback": True,
    }
    base.update(overrides)
    return Settings.model_validate(base)


class TestRAGFactoryGuards:
    """Verify factory-level provider selection correctness and production guards."""

    def test_test_embedding_provider_allowed_in_development(self) -> None:
        """TestEmbeddingProvider must be usable in development environment."""
        from aegisai.rag.factory import create_rag_pipeline

        settings = _make_settings(
            app_env="development",
            rag_embedding_provider="test",
            rag_vector_store="memory",
            rag_reranker_provider="heuristic",
        )
        pipeline = create_rag_pipeline(settings)
        from aegisai.rag.embeddings.test_provider import TestEmbeddingProvider

        assert isinstance(pipeline.embedding_provider, TestEmbeddingProvider)

    def test_test_embedding_provider_forbidden_in_production(self) -> None:
        """TestEmbeddingProvider must be rejected when app_env='production'."""
        from aegisai.rag.factory import create_rag_pipeline

        settings = _make_settings(
            app_env="production",
            rag_embedding_provider="test",
            rag_vector_store="memory",
            rag_reranker_provider="heuristic",
        )
        with pytest.raises(ValueError, match="not allowed when app_env='production'"):
            create_rag_pipeline(settings)

    def test_unknown_embedding_provider_raises_value_error(self) -> None:
        """An unrecognised rag_embedding_provider value must raise ValueError."""
        from aegisai.rag.factory import create_rag_pipeline

        # Settings validation catches Literal type mismatches, so we bypass by
        # patching the attribute directly on the settings object.
        settings = _make_settings()
        object.__setattr__(settings, "rag_embedding_provider", "nonexistent_provider")

        with pytest.raises(ValueError, match="Unknown embedding provider"):
            create_rag_pipeline(settings)

    def test_unknown_vector_store_raises_value_error(self) -> None:
        """An unrecognised rag_vector_store value must raise ValueError."""
        from aegisai.rag.factory import create_rag_pipeline

        settings = _make_settings()
        object.__setattr__(settings, "rag_vector_store", "nonexistent_store")

        with pytest.raises(ValueError, match="Unknown vector store backend"):
            create_rag_pipeline(settings)

    def test_unknown_reranker_provider_raises_value_error(self) -> None:
        """An unrecognised rag_reranker_provider value must raise ValueError."""
        from aegisai.rag.factory import create_rag_pipeline

        settings = _make_settings()
        object.__setattr__(settings, "rag_reranker_provider", "nonexistent_reranker")

        with pytest.raises(ValueError, match="Unknown reranker provider"):
            create_rag_pipeline(settings)

    def test_passthrough_reranker_selected_when_configured(self) -> None:
        """PassThroughReranker is used when rag_reranker_provider='passthrough'."""
        from aegisai.rag.factory import create_rag_pipeline
        from aegisai.rag.reranking.passthrough import PassThroughReranker

        settings = _make_settings(rag_reranker_provider="passthrough")
        pipeline = create_rag_pipeline(settings)
        assert isinstance(pipeline.reranker, PassThroughReranker)

    def test_cross_encoder_reranker_selected_when_configured(self) -> None:
        """CrossEncoderReranker is used when rag_reranker_provider='cross_encoder'."""
        from aegisai.rag.factory import create_rag_pipeline
        from aegisai.rag.reranking.cross_encoder import CrossEncoderReranker

        settings = _make_settings(
            rag_reranker_provider="cross_encoder",
            rag_reranker_allow_heuristic_fallback=False,
        )
        pipeline = create_rag_pipeline(settings)
        assert isinstance(pipeline.reranker, CrossEncoderReranker)
        # Verify the no-fallback flag was passed through correctly.
        assert pipeline.reranker._allow_heuristic_fallback is False

    def test_cross_encoder_with_fallback_true_propagates_flag(self) -> None:
        """allow_heuristic_fallback=True must be passed to CrossEncoderReranker."""
        from aegisai.rag.factory import create_rag_pipeline
        from aegisai.rag.reranking.cross_encoder import CrossEncoderReranker

        settings = _make_settings(
            rag_reranker_provider="cross_encoder",
            rag_reranker_allow_heuristic_fallback=True,
        )
        pipeline = create_rag_pipeline(settings)
        assert isinstance(pipeline.reranker, CrossEncoderReranker)
        assert pipeline.reranker._allow_heuristic_fallback is True

    def test_factory_is_stateless_creates_new_pipeline_each_call(self) -> None:
        """Each call to create_rag_pipeline must return a fresh RAGPipeline instance."""
        from aegisai.rag.factory import create_rag_pipeline

        settings = _make_settings()
        pipeline_a = create_rag_pipeline(settings)
        pipeline_b = create_rag_pipeline(settings)
        assert pipeline_a is not pipeline_b

    def test_heuristic_reranker_is_dedicated_class_not_cross_encoder(self) -> None:
        """'heuristic' provider must resolve to HeuristicReranker, not CrossEncoderReranker."""
        from aegisai.rag.factory import create_rag_pipeline
        from aegisai.rag.reranking.heuristic import HeuristicReranker

        settings = _make_settings(rag_reranker_provider="heuristic")
        pipeline = create_rag_pipeline(settings)
        assert isinstance(pipeline.reranker, HeuristicReranker), (
            f"Expected HeuristicReranker, got {type(pipeline.reranker).__name__}"
        )

    def test_heuristic_reranker_configured_in_test_settings(self) -> None:
        """The test conftest must have configured the heuristic reranker explicitly."""
        import os

        assert os.environ.get("RAG_RERANKER_PROVIDER") == "heuristic", (
            "conftest.py must set RAG_RERANKER_PROVIDER=heuristic for unit tests"
        )
        assert os.environ.get("RAG_RERANKER_ALLOW_HEURISTIC_FALLBACK", "").lower() == "true", (
            "conftest.py must set RAG_RERANKER_ALLOW_HEURISTIC_FALLBACK=true for unit tests"
        )
