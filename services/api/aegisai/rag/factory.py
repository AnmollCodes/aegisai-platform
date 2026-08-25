"""
AegisAI — RAG Pipeline Factory

Constructs configured RAGPipeline instances based on application settings.

Responsibilities:
- Selects and instantiates the correct VectorStore implementation.
- Selects and instantiates the correct EmbeddingProvider implementation.
- Selects and instantiates the correct Reranker implementation.
- Enforces hard configuration invariants (dimension match, provider restrictions).
- Prevents TestEmbeddingProvider from being used in production.
- Emits structured telemetry on pipeline construction.

Design note: This factory is intentionally stateless — it creates a new pipeline
on each call. Lifecycle management (singleton, teardown) is the responsibility of
the caller (FastAPI lifespan in app.state, or test fixtures). Do not introduce
module-level singletons here.
"""

from __future__ import annotations

from aegisai.config import Settings, get_settings
from aegisai.logging import get_logger
from aegisai.models.gateway import ModelGateway
from aegisai.rag.embeddings.base import EmbeddingProvider
from aegisai.rag.embeddings.local import LocalEmbeddingProvider
from aegisai.rag.embeddings.test_provider import TestEmbeddingProvider
from aegisai.rag.pipeline import RAGPipeline
from aegisai.rag.prompts.manager import PromptManager, RetrievalConfigManager
from aegisai.rag.reranking.base import Reranker
from aegisai.rag.reranking.cross_encoder import CrossEncoderReranker
from aegisai.rag.reranking.heuristic import HeuristicReranker
from aegisai.rag.reranking.passthrough import PassThroughReranker
from aegisai.rag.vectorstore.base import VectorStore
from aegisai.rag.vectorstore.memory import MemoryVectorStore
from aegisai.rag.vectorstore.pgvector import PGVectorStore

logger = get_logger(__name__)


def create_rag_pipeline(settings: Settings | None = None) -> RAGPipeline:
    """Construct a fully configured RAGPipeline instance from application settings.

    This function is a pure factory: it creates a new RAGPipeline on each call.
    It does NOT cache or manage the pipeline lifecycle. Call it once per
    application startup and store the result in app.state.

    Args:
        settings: Optional Settings instance. Defaults to get_settings().

    Returns:
        Fully configured RAGPipeline ready for use.

    Raises:
        ValueError: On invalid or incompatible configuration combinations.
        RuntimeError: If a required provider cannot be initialised.
    """
    cfg = settings or get_settings()

    # ── 1. Vector Store ───────────────────────────────────────────────────────
    vector_store: VectorStore
    if cfg.rag_vector_store == "pgvector":
        logger.info("initializing_pgvector_store")
        vector_store = PGVectorStore()
    elif cfg.rag_vector_store == "memory":
        logger.info("initializing_memory_vector_store_for_testing")
        vector_store = MemoryVectorStore()
    else:
        msg = f"Unknown vector store backend: {cfg.rag_vector_store!r}"
        raise ValueError(msg)

    # ── 2. Embedding Provider ─────────────────────────────────────────────────
    embedding_provider: EmbeddingProvider
    if cfg.rag_embedding_provider == "local":
        embedding_provider = LocalEmbeddingProvider(
            model_name=cfg.rag_embedding_model,
            dimension=cfg.rag_embedding_dimension,
        )
    elif cfg.rag_embedding_provider == "test":
        # TestEmbeddingProvider is explicitly forbidden in production.
        # This is the factory-level guard that prevents accidental test config
        # leaking into a production deployment.
        if cfg.is_production:
            msg = (
                "rag_embedding_provider='test' is not allowed when app_env='production'. "
                "Set RAG_EMBEDDING_PROVIDER=local in the production environment."
            )
            raise ValueError(msg)
        logger.info(
            "initializing_test_embedding_provider_for_non_production",
            app_env=cfg.app_env,
        )
        embedding_provider = TestEmbeddingProvider(
            dimension=cfg.rag_embedding_dimension,
        )
    else:
        msg = f"Unknown embedding provider: {cfg.rag_embedding_provider!r}"
        raise ValueError(msg)

    # Hard configuration invariant: embedding dimension must match the schema
    # expected by PGVectorStore (384 for bge-small-en-v1.5).
    if embedding_provider.dimension != 384:
        msg = (
            f"Embedding provider dimension ({embedding_provider.dimension}) does not "
            f"match pgvector database schema (384). "
            f"Update rag_embedding_dimension or change the embedding model."
        )
        raise ValueError(msg)

    # ── 3. Reranker ───────────────────────────────────────────────────────────
    reranker: Reranker
    if cfg.rag_reranker_provider == "cross_encoder":
        reranker = CrossEncoderReranker(
            model_name=cfg.rag_reranker_model,
            allow_heuristic_fallback=cfg.rag_reranker_allow_heuristic_fallback,
        )
    elif cfg.rag_reranker_provider == "heuristic":
        # Explicit heuristic mode: word-overlap scoring, no model download.
        # Used for offline development and CI without GPU access.
        # This is NOT a fallback — it is the deliberately configured provider.
        logger.info("initializing_heuristic_reranker_for_offline_mode")
        reranker = HeuristicReranker()
    elif cfg.rag_reranker_provider == "passthrough":
        logger.info("initializing_passthrough_reranker")
        reranker = PassThroughReranker()
    else:
        msg = f"Unknown reranker provider: {cfg.rag_reranker_provider!r}"
        raise ValueError(msg)

    # ── 4. Shared Components ──────────────────────────────────────────────────
    model_gw = ModelGateway()
    prompt_mgr = PromptManager()
    config_mgr = RetrievalConfigManager()

    logger.info(
        "rag_pipeline_constructed",
        vector_store=cfg.rag_vector_store,
        embedding_provider=cfg.rag_embedding_provider,
        embedding_model=cfg.rag_embedding_model,
        embedding_dimension=embedding_provider.dimension,
        reranker_provider=cfg.rag_reranker_provider,
        reranker_model=cfg.rag_reranker_model,
        reranker_allow_fallback=cfg.rag_reranker_allow_heuristic_fallback,
    )

    return RAGPipeline(
        vector_store=vector_store,
        embedding_provider=embedding_provider,
        model_gateway=model_gw,
        reranker=reranker,
        prompt_manager=prompt_mgr,
        config_manager=config_mgr,
    )
