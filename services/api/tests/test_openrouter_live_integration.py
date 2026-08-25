"""
AegisAI — Live OpenRouter Integration Verification Suite

Gated strictly by:
- AEGIS_LIVE_LLM_TEST=1
- Valid OPENROUTER_API_KEY

When either is missing, all tests in this suite are SKIPPED (not passed).

Verifies against live OpenRouter API:
1. Protocol correctness, model availability, and normalization with pinned model
2. Authentication failure rejection without retry or secret leakage
3. End-to-end RAG query answering backed by live OpenRouter LLM inference
"""

from __future__ import annotations

import os
import uuid

import pytest
import sqlalchemy as sa

from aegisai.config import Settings
from aegisai.database.connection import close_db, get_session_factory, init_db
from aegisai.models.errors import ProviderAuthError
from aegisai.models.gateway import ModelGateway
from aegisai.models.providers.openrouter import OpenRouterProvider
from aegisai.models.types import ChatMessage, LLMRequest
from aegisai.rag.embeddings.local import LocalEmbeddingProvider
from aegisai.rag.factory import create_rag_pipeline
from aegisai.rag.reranking.cross_encoder import CrossEncoderReranker
from aegisai.rag.types import IngestDocumentRequest, RAGQueryRequest
from aegisai.rag.vectorstore.pgvector import PGVectorStore


def _is_valid_live_key(key: str) -> bool:
    """Check if the provided key is a non-placeholder OpenRouter key."""
    if not key or not key.strip():
        return False
    clean = key.strip().strip('"').strip("'")
    placeholders = (
        "test-key-not-real",
        "your_openrouter_api_key_here",
        "test_key_for_openrouter_dev",
        "test_key",
    )
    if clean in placeholders or clean.startswith("test_key_") or clean.startswith("test-key"):
        return False
    return len(clean) > 20


def _get_live_api_key() -> str:
    """Extract valid OpenRouter API key from environment or project .env."""
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if _is_valid_live_key(key):
        return key.strip().strip('"').strip("'")

    # Check root .env file if running locally
    dotenv_path = os.path.join(os.path.dirname(__file__), "..", "..", "..", ".env")
    if os.path.exists(dotenv_path):
        with open(dotenv_path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("OPENROUTER_API_KEY="):
                    val = line.split("=", 1)[1].strip()
                    if _is_valid_live_key(val):
                        return val.strip('"').strip("'")
    return ""


def _require_live_llm_test() -> str:
    """Helper to check prerequisites and skip if not enabled."""
    if os.environ.get("AEGIS_LIVE_LLM_TEST", "") != "1":
        pytest.skip("AEGIS_LIVE_LLM_TEST=1 not set. Skipping live OpenRouter integration tests.")

    api_key = _get_live_api_key()
    if not api_key:
        pytest.skip(
            "Valid live OPENROUTER_API_KEY not found in environment or .env "
            "(placeholder key detected). Skipping live OpenRouter integration tests."
        )
    return api_key


def _get_pinned_model() -> str:
    """Return the pinned free model identifier for live testing."""
    return os.environ.get("OPENROUTER_LIVE_TEST_MODEL", "nvidia/nemotron-3.5-lightning:free")


@pytest.mark.integration
@pytest.mark.live_llm
class TestOpenRouterLiveSmoke:
    """Live smoke test against OpenRouter using a pinned free model."""

    @pytest.mark.asyncio
    async def test_live_openrouter_smoke_pinned_model(self) -> None:
        """Execute real completion through ModelGateway -> OpenRouterProvider -> OpenRouter."""
        api_key = _require_live_llm_test()
        pinned_model = _get_pinned_model()

        settings = Settings.model_validate(
            {
                "app_env": "development",
                "openrouter_api_key": api_key,
                "database_url": "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test",
                "secret_key": "test-secret-key-for-live-testing-1234",
                "primary_model": pinned_model,
            }
        )

        gateway = ModelGateway(settings=settings)

        req = LLMRequest(
            messages=[
                ChatMessage.system(
                    "You are a test assistant. Answer with exactly the requested word."
                ),
                ChatMessage.user("Respond with the single word: CONFIRMED"),
            ],
            model=pinned_model,
            temperature=0.0,
            max_tokens=20,
        )

        try:
            response = await gateway.complete(req)

            # Protocol invariants
            assert response.content is not None
            assert len(response.content.strip()) > 0
            assert response.provider == "openrouter"
            assert response.model == pinned_model
            assert response.actual_model != ""
            assert response.usage.prompt_tokens > 0
            assert response.usage.completion_tokens > 0
            assert response.usage.total_tokens > 0
            assert response.latency_ms > 0
            assert response.cost.pricing_available is True
            assert response.cost.total_cost_usd == 0.0  # Free model
        finally:
            await gateway.close()

    @pytest.mark.asyncio
    async def test_live_openrouter_auth_failure_with_invalid_key(self) -> None:
        """Live test verifying that invalid key fails with ProviderAuthError without retrying."""
        if os.environ.get("AEGIS_LIVE_LLM_TEST", "") != "1":
            pytest.skip(
                "AEGIS_LIVE_LLM_TEST=1 not set. Skipping live OpenRouter integration tests."
            )
        pinned_model = _get_pinned_model()

        # Intentionally invalid key (valid format, but rejected by OpenRouter)
        invalid_key = "REDACTED_OPENROUTER_TEST_KEY"
        provider = OpenRouterProvider(api_key=invalid_key)
        gateway = ModelGateway(provider=provider, max_retries=1)

        req = LLMRequest(
            messages=[ChatMessage.user("Hello")],
            model=pinned_model,
            max_tokens=10,
        )

        try:
            with pytest.raises(ProviderAuthError) as exc_info:
                await gateway.complete(req)

            assert exc_info.value.retryable is False
            assert "authentication failed" in str(exc_info.value).lower()
        finally:
            await gateway.close()


@pytest.mark.integration
@pytest.mark.live_llm
class TestOpenRouterLiveRAGPipeline:
    """Verify live OpenRouter inference within the real production RAG QA pipeline."""

    @pytest.mark.asyncio
    async def test_live_openrouter_rag_query_end_to_end(self) -> None:
        """Execute end-to-end RAG query flow with real OpenRouter LLM generation."""
        api_key = _require_live_llm_test()
        pinned_model = _get_pinned_model()

        live_provider = OpenRouterProvider(api_key=api_key)
        settings = Settings.model_validate(
            {
                "app_env": "development",
                "openrouter_api_key": api_key,
                "database_url": "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test",
                "secret_key": "test-secret-key-for-live-testing-1234",
                "primary_model": pinned_model,
                "rag_embedding_provider": "local",
                "rag_embedding_model": "BAAI/bge-small-en-v1.5",
                "rag_embedding_dimension": 384,
                "rag_vector_store": "pgvector",
                "rag_reranker_provider": "cross_encoder",
                "rag_reranker_model": "BAAI/bge-reranker-v2-m3",
                "rag_reranker_allow_heuristic_fallback": False,
            }
        )

        init_db(settings.database_url_str)
        session_factory = get_session_factory()
        tenant_id = str(uuid.uuid4())

        # Ensure tenant exists in PostgreSQL database
        async with session_factory() as session, session.begin():
            await session.execute(
                sa.text("""
                INSERT INTO tenants (id, slug, name)
                VALUES (:id, :slug, 'Live RAG Test Tenant')
                ON CONFLICT (id) DO NOTHING;
            """),
                {"id": tenant_id, "slug": f"live-rag-{tenant_id[:8]}"},
            )

        gateway = ModelGateway(provider=live_provider, settings=settings)
        pipeline = create_rag_pipeline(settings)
        pipeline.model_gateway = gateway

        # Assert runtime classes directly (Part 3: No test doubles in live path)
        assert isinstance(pipeline.embedding_provider, LocalEmbeddingProvider)
        assert isinstance(pipeline.vector_store, PGVectorStore)
        assert isinstance(pipeline.reranker, CrossEncoderReranker)
        assert isinstance(gateway.provider, OpenRouterProvider)
        assert settings.rag_reranker_allow_heuristic_fallback is False
        assert settings.rag_reranker_provider == "cross_encoder"
        assert pipeline.reranker._allow_heuristic_fallback is False
        assert pipeline.reranker.is_using_fallback is False

        try:
            # 1. Ingest document into PostgreSQL pgvector
            ingest_req = IngestDocumentRequest(
                title="AegisAI Security Compliance Standard",
                content=(
                    "The AegisAI platform mandates continuous automated compliance audits. "
                    "All microservices must implement cryptographic audit logging and mTLS."
                ),
                source_type="text",
            )
            ingest_res = await pipeline.ingest_document(tenant_id, ingest_req)
            assert ingest_res.total_chunks > 0

            # 2. Query with live OpenRouter LLM
            query_req = RAGQueryRequest(
                query="What does the AegisAI platform mandate for microservices?",
                top_k=2,
            )
            query_res = await pipeline.query(tenant_id, query_req)

            # 3. Assert live response invariants
            assert query_res.answer != ""
            assert len(query_res.citations) > 0
            assert query_res.citations[0].document_title == "AegisAI Security Compliance Standard"
            assert len(query_res.retrieved_chunks) >= 1
            assert query_res.latency_ms > 0
            assert query_res.model == pinned_model
            assert query_res.is_grounded is True
            assert query_res.fallback_used is False
            assert query_res.tokens_used > 0

            print("\n--- [LIVE RAG VERIFIED TELEMETRY] ---")
            print(f"embedding_provider={settings.rag_embedding_provider}")
            print(f"embedding_model={settings.rag_embedding_model}")
            print(f"vector_store={settings.rag_vector_store}")
            print(f"reranker_provider={settings.rag_reranker_provider}")
            print(f"reranker_model={settings.rag_reranker_model}")
            print(f"reranker_fallback_used={query_res.fallback_used}")
            print(f"llm_provider={gateway.provider.provider_name}")
            print(f"llm_model={query_res.actual_model or query_res.model}")
            print(f"citations_count={len(query_res.citations)}")
            print(f"retrieved_chunks_count={len(query_res.retrieved_chunks)}")
            print(f"tokens_used={query_res.tokens_used}")
            print(f"is_grounded={query_res.is_grounded}")
            print("---------------------------------------\n")

        finally:
            await pipeline.close()
            await gateway.close()
            await close_db()
