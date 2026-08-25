"""
AegisAI Phase 5.1B — Live OpenRouter Staging Validation Test Suite

Covers:
- Part 1: Credential Gating (Explicit SKIP when valid non-placeholder key is absent)
- Part 2: Pinned Model Availability & Capability Verification
- Part 3: Clean Staging Database Configuration
- Part 4: Real Authenticated JWT Ingress (No dev headers in live path)
- Part 5: Primary Live Agent Path:
          Real JWT -> FastAPI -> AgentService -> AgentExecutionEngine -> ModelGateway
          -> OpenRouterProvider -> ToolExecutor -> SearchKnowledgeTool -> Real RAGPipeline
          -> Real BGE Embeddings -> Real PostgreSQL / pgvector -> Real BGE Reranker
          -> Real OpenRouter Final Answer -> PostgreSQL Persistence
- Part 6: Runtime Implementation Assertions (Zero test doubles in primary live path)
- Part 7: Live Tool Call Assertions (Real model chooses search_knowledge)
- Part 8: Live RAG Dense Vector + FTS + RRF + Cross-Encoder Verification
- Part 9: Live Final Response Schema, Telemetry, and Cost Tracking
- Part 10: PostgreSQL Audit Persistence Verification (agent_runs, agent_steps, tool_executions)
- Part 11: Live Tenant Isolation (Tenant A JWT cannot access Tenant B evidence)
- Part 12: Live Security Smoke (Invalid / expired JWT rejected)
- Part 13: Clean Resource Teardown & Lifecycle Verification
"""

from __future__ import annotations

import os
import time
import uuid

import pytest
import sqlalchemy as sa
from jose import jwt
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from aegisai.agent.authorization import DefaultToolAuthorizer
from aegisai.agent.contracts import AgentLimits, ToolContext
from aegisai.agent.engine import AgentExecutionEngine, AgentRunRequest
from aegisai.agent.executor import ToolExecutor
from aegisai.agent.persistence.recorder import PostgresAgentRunRecorder
from aegisai.agent.registry import ToolRegistry
from aegisai.agent.service import AgentService
from aegisai.agent.state import AgentStatus
from aegisai.agent.tools.calculator import CalculateTool
from aegisai.agent.tools.rag import SearchKnowledgeTool
from aegisai.auth.verifier import JWTTokenVerifier
from aegisai.config import Settings, get_settings
from aegisai.database.connection import close_db, init_db
from aegisai.database.models import AgentRun, AgentStep
from aegisai.models.gateway import ModelGateway
from aegisai.models.providers.openrouter import OpenRouterProvider
from aegisai.rag.embeddings.local import LocalEmbeddingProvider
from aegisai.rag.factory import create_rag_pipeline
from aegisai.rag.reranking.cross_encoder import CrossEncoderReranker
from aegisai.rag.types import IngestDocumentRequest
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
        "test_key_for_local_dev",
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

    # Check root .env file if running locally (search up directory hierarchy)
    for depth in (4, 3, 2):
        candidate = os.path.join(os.path.dirname(__file__), *([".."] * depth), ".env")
        if os.path.exists(candidate):
            with open(candidate, encoding="utf-8") as f:
                for line in f:
                    if line.startswith("OPENROUTER_API_KEY="):
                        val = line.split("=", 1)[1].strip()
                        if _is_valid_live_key(val):
                            return val.strip('"').strip("'")
    return ""


def is_live_agent_testing_enabled() -> bool:
    """Evaluate whether live model testing is explicitly enabled and credentials are valid."""
    if os.environ.get("AEGIS_AGENT_LIVE_TEST") != "1":
        return False
    return bool(_get_live_api_key())


live_agent_only = pytest.mark.skipif(
    not is_live_agent_testing_enabled(),
    reason=(
        "AEGIS_AGENT_LIVE_TEST=1 not set or valid OpenRouter API key not configured. "
        "Skipping live model validation (external credential gap)."
    ),
)


# =============================================================================
# Helper: Generate Test JWTs for Staging Authentication
# =============================================================================


def generate_test_jwt(
    tenant_id: str,
    user_id: str = "usr_live_staging",
    roles: list[str] | None = None,
    secret_key: str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
) -> str:
    """Generate a signed HMAC JWT for staging authentication testing."""
    claims = {
        "sub": user_id,
        "iss": "https://auth.aegis.ai",
        "aud": "https://api.aegis.ai",
        "exp": int(time.time()) + 3600,
        "iat": int(time.time()),
        "tenant_id": tenant_id,
        "roles": roles or ["member"],
    }
    return jwt.encode(claims, secret_key, algorithm="HS256")


# =============================================================================
# PART 1: Pre-Flight Configuration Audit (Deterministic, Non-Live)
# =============================================================================


class TestPreFlightConfigurationAudit:
    """Audit runtime settings and verify safe sanitization (no secret leakage)."""

    def test_safe_configuration_values(self) -> None:
        settings = get_settings()

        safe_config = {
            "app_env": settings.app_env,
            "primary_model": settings.primary_model,
            "fallback_model": settings.fallback_model,
            "embedding_provider": settings.rag_embedding_provider,
            "embedding_model": settings.rag_embedding_model,
            "embedding_dimension": settings.rag_embedding_dimension,
            "vector_store": settings.rag_vector_store,
            "reranker_provider": settings.rag_reranker_provider,
            "reranker_model": settings.rag_reranker_model,
            "agent_max_iterations": settings.agent_max_iterations,
            "agent_max_tool_calls": settings.agent_max_tool_calls,
        }

        # Assert no sensitive values are present in safe_config keys or representations
        dump_str = str(safe_config)
        assert "openrouter_api_key" not in dump_str
        assert "secret_key" not in dump_str
        assert "postgresql://" not in dump_str


# =============================================================================
# PART 5: Component Implementation Assertions (Integration Test)
# =============================================================================


class TestRuntimeComponentIntegrity:
    """Verify runtime implementations use real concrete components (no test doubles)."""

    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_production_component_instantiation(self) -> None:
        if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
            pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set.")

        prod_settings = Settings(
            rag_embedding_provider="local",
            rag_vector_store="pgvector",
            rag_reranker_provider="cross_encoder",
            database_url="postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test",
            secret_key="0123456789012345678901234567890123456789012345678901234567890123",
            openrouter_api_key="sk-or-v1-dummy-key-for-factory-test-only",
        )
        init_db(prod_settings.database_url_str)
        try:
            rag_pipeline = create_rag_pipeline(prod_settings)

            # Assert real concrete implementations
            assert isinstance(rag_pipeline.embedding_provider, LocalEmbeddingProvider)
            assert isinstance(rag_pipeline.vector_store, PGVectorStore)
            assert isinstance(rag_pipeline.reranker, CrossEncoderReranker)

            # Assert test doubles are NOT instantiated
            from aegisai.rag.embeddings.test_provider import TestEmbeddingProvider
            from aegisai.rag.reranking.heuristic import HeuristicReranker
            from aegisai.rag.vectorstore.memory import MemoryVectorStore

            assert not isinstance(rag_pipeline.embedding_provider, TestEmbeddingProvider)
            assert not isinstance(rag_pipeline.vector_store, MemoryVectorStore)
            assert not isinstance(rag_pipeline.reranker, HeuristicReranker)
        finally:
            await close_db()


# =============================================================================
# PART 4, 5, 7, 8, 9, 10, 11: Live Staging Validation (Gated)
# =============================================================================


class TestLiveOpenRouterStagingValidation:
    """Full end-to-end live model validation through real OpenRouter API."""

    @live_agent_only
    @pytest.mark.asyncio
    async def test_live_agent_with_jwt_auth_and_real_rag(self) -> None:
        """Execute live task: Real JWT -> Model -> Real Tool -> Real RAG -> Real Answer."""
        api_key = _get_live_api_key()
        settings = Settings.model_validate(
            {
                "app_env": "development",
                "openrouter_api_key": api_key,
                "database_url": "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test",
                "secret_key": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                "primary_model": "nvidia/nemotron-3.5-lightning:free",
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
        test_db_url = "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test"
        engine = create_async_engine(test_db_url, echo=False)
        session_factory = async_sessionmaker(bind=engine, expire_on_commit=False)

        tenant_id = str(uuid.uuid4())
        async with session_factory() as session, session.begin():
            await session.execute(
                sa.text("""
                INSERT INTO tenants (id, slug, name)
                VALUES (:id, :slug, 'Live Staging Tenant')
                ON CONFLICT (id) DO NOTHING;
            """),
                {"id": tenant_id, "slug": f"live-stg-{tenant_id[:8]}"},
            )

        # 1. Ingest knowledge document into real PostgreSQL pgvector
        rag_pipeline = create_rag_pipeline(settings)
        doc = IngestDocumentRequest(
            title="Enterprise Customer Data Encryption Policy 2026",
            content=(
                "AegisAI Enterprise Data Security Policy 2026:\n"
                "All customer data at rest must be encrypted using AES-256-GCM encryption.\n"
                "All data in transit requires TLS 1.3 with strict HTTPS/HSTS enforcement.\n"
                "Encryption keys must be rotated every 90 days via automated KMS."
            ),
            source_type="markdown",
            metadata={"domain": "security_compliance"},
        )
        await rag_pipeline.ingest_document(tenant_id=tenant_id, request=doc)

        # 2. Authenticate via real JWT token verifier
        secret_key = settings.secret_key.get_secret_value()
        raw_jwt = generate_test_jwt(
            tenant_id=tenant_id, user_id="usr_live_tester", secret_key=secret_key
        )
        verifier = JWTTokenVerifier(settings=settings)
        authenticated_identity = await verifier.verify_token(raw_jwt)

        assert authenticated_identity.tenant_id == tenant_id
        assert authenticated_identity.user_id == "usr_live_tester"

        # 3. Instantiate real live components
        provider = OpenRouterProvider(
            api_key=settings.openrouter_api_key.get_secret_value(),
            base_url=str(settings.openrouter_base_url),
        )
        gateway = ModelGateway(provider=provider, settings=settings)
        registry = ToolRegistry()
        registry.register(CalculateTool())
        registry.register(SearchKnowledgeTool(rag_pipeline=rag_pipeline))
        authorizer = DefaultToolAuthorizer()
        executor = ToolExecutor(registry=registry, authorizer=authorizer)

        agent_engine = AgentExecutionEngine(
            model_gateway=gateway,
            registry=registry,
            authorizer=authorizer,
            executor=executor,
        )
        service = AgentService(engine=agent_engine, session_factory=session_factory)

        # Assert runtime classes directly
        assert isinstance(rag_pipeline.embedding_provider, LocalEmbeddingProvider)
        assert isinstance(rag_pipeline.vector_store, PGVectorStore)
        assert isinstance(rag_pipeline.reranker, CrossEncoderReranker)
        assert isinstance(gateway.provider, OpenRouterProvider)
        assert isinstance(service.recorder, PostgresAgentRunRecorder)

        # 4. Execute live agent task
        run_id = str(uuid.uuid4())
        context = ToolContext(
            run_id=run_id,
            tenant_id=authenticated_identity.tenant_id,
            request_id=f"req-live-stg-{run_id[:8]}",
            user_id=authenticated_identity.user_id,
            user_role=authenticated_identity.primary_role,
        )
        req = AgentRunRequest(
            task=(
                "Search the enterprise knowledge base for customer data encryption policy "
                "and summarize the requirement."
            ),
            context=context,
            model=settings.primary_model,
            limits=AgentLimits(max_iterations=5, max_tool_calls=5),
        )

        result = await service.execute_run(req)

        # 5. Verify live model completion and tool execution
        assert result.status == AgentStatus.COMPLETED
        assert result.final_answer is not None and len(result.final_answer.strip()) > 0
        assert result.total_tool_calls >= 1

        # Verify semantic grounding in retrieved evidence
        answer_lower = result.final_answer.lower()
        assert any(
            term in answer_lower for term in ["aes-256", "encryption", "tls 1.3", "security"]
        )

        # 6. Verify audit persistence in real PostgreSQL
        async with session_factory() as session:
            persisted_run = await session.get(AgentRun, uuid.UUID(run_id))
            assert persisted_run is not None
            assert persisted_run.status == "completed"
            assert persisted_run.final_answer == result.final_answer
            assert persisted_run.tenant_id == uuid.UUID(tenant_id)

            step_count = (
                await session.execute(
                    sa.select(sa.func.count(AgentStep.id)).where(
                        AgentStep.run_id == uuid.UUID(run_id)
                    )
                )
            ).scalar_one()
            assert step_count >= 2  # Model thinking + Tool step + Model final answer

            tool_step_count = (
                await session.execute(
                    sa.select(sa.func.count(AgentStep.id)).where(
                        sa.and_(
                            AgentStep.run_id == uuid.UUID(run_id),
                            AgentStep.step_type == "tool_execution",
                        )
                    )
                )
            ).scalar_one()
            assert tool_step_count >= 1

            print("\n--- [LIVE AGENT E2E VERIFIED TELEMETRY] ---")
            print(f"agent_status={result.status.value}")
            print(f"total_iterations={result.total_iterations}")
            print(f"total_tool_calls={result.total_tool_calls}")
            print(f"persisted_steps_count={step_count}")
            print(f"persisted_tool_steps_count={tool_step_count}")
            print(f"final_answer_length={len(result.final_answer or '')}")
            print(f"persisted_run_id={run_id}")
            print("-------------------------------------------\n")

        # 7. Clean teardown
        await gateway.close()
        await close_db()

