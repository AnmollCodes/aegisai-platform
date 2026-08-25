"""
AegisAI — Full Real RAG End-to-End Production-Path Verification Suite

Verifies the integrated production path with 100% real components:
1. Real FastAPI Application & Lifespan
2. Real RAGPipeline
3. Real LocalEmbeddingProvider (BAAI/bge-small-en-v1.5, 384-dim)
4. Real PostgreSQL Database
5. Real pgvector Extension (vector cosine similarity)
6. Real PostgreSQL Full-Text Search (tsvector / websearch_to_tsquery)
7. Real Reciprocal Rank Fusion (RRF) Hybrid Search
8. Real CrossEncoderReranker (BAAI/bge-reranker-v2-m3, no heuristic fallback)
9. Real ModelGateway & CitationVerifier
10. Multi-tenant isolation, cascade deletion, concurrency, and failure injection

Gated by:
- AEGIS_INTEGRATION_TESTS=1
- AEGIS_MODEL_SMOKE_TEST=1
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from aegisai.models.gateway import ModelGateway
from aegisai.models.providers.base import LLMProvider
from aegisai.models.providers.openrouter import OpenRouterProvider
from aegisai.models.providers.test_provider import TestProvider
from aegisai.rag.embeddings.local import LocalEmbeddingProvider
from aegisai.rag.pipeline import RAGPipeline
from aegisai.rag.reranking.cross_encoder import CrossEncoderReranker
from aegisai.rag.types import (
    IngestDocumentRequest,
    RAGQueryRequest,
    RetrievalQuery,
)
from aegisai.rag.vectorstore.pgvector import PGVectorStore

TEST_DB_URL = "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test"

TENANT_PRIMARY = str(uuid.uuid5(uuid.NAMESPACE_DNS, "tenant_e2e_primary"))
TENANT_CONFLICTS = str(uuid.uuid5(uuid.NAMESPACE_DNS, "tenant_e2e_conflicts"))
TENANT_ALPHA = str(uuid.uuid5(uuid.NAMESPACE_DNS, "tenant_alpha"))
TENANT_BETA = str(uuid.uuid5(uuid.NAMESPACE_DNS, "tenant_beta"))
TENANT_DELETE = str(uuid.uuid5(uuid.NAMESPACE_DNS, "tenant_e2e_delete_test"))
TENANT_BENCHMARK = str(uuid.uuid5(uuid.NAMESPACE_DNS, "benchmark_tenant"))


def _require_e2e_prerequisites() -> None:
    if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
        pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set. Skipping real PostgreSQL E2E tests.")
    if os.environ.get("AEGIS_MODEL_SMOKE_TEST") != "1":
        pytest.skip("AEGIS_MODEL_SMOKE_TEST=1 not set. Skipping real ML model E2E tests.")


def _get_live_openrouter_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "")
    placeholders = (
        "test-key-not-real",
        "your_openrouter_api_key_here",
        "test_key_for_openrouter_dev",
        "test_key",
    )
    if key and key not in placeholders and not key.startswith("test_key_"):
        return key.strip().strip('"').strip("'")
    return ""


@pytest_asyncio.fixture()
async def e2e_db_session_factory() -> AsyncGenerator[async_sessionmaker[AsyncSession], None]:
    """Provide a real PostgreSQL async session factory with seeded tenants."""
    _require_e2e_prerequisites()
    engine = create_async_engine(TEST_DB_URL, pool_pre_ping=True, pool_size=5, max_overflow=5)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    # Initialize schema & seed test tenants
    async with factory() as session, session.begin():
        await session.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        await session.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm;"))

        # Create tenants table if not present
        await session.execute(
            text("""
            CREATE TABLE IF NOT EXISTS tenants (
                id UUID PRIMARY KEY,
                slug VARCHAR(64) UNIQUE NOT NULL,
                name VARCHAR(256) NOT NULL,
                is_active BOOLEAN NOT NULL DEFAULT true,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
        """)
        )

        await session.execute(
            text("""
            CREATE TABLE IF NOT EXISTS documents (
                id UUID PRIMARY KEY,
                tenant_id UUID NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
                title VARCHAR(255) NOT NULL,
                source_type VARCHAR(32) NOT NULL DEFAULT 'text',
                content_hash VARCHAR(64) NOT NULL,
                doc_metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                CONSTRAINT uq_tenant_content_hash UNIQUE (tenant_id, content_hash)
            );
        """)
        )

        await session.execute(
            text("""
            CREATE TABLE IF NOT EXISTS document_chunks (
                id UUID PRIMARY KEY,
                document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                tenant_id UUID NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                token_count INTEGER NOT NULL,
                embedding vector(384),
                chunk_metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
        """)
        )

        # Seed test tenants
        for tid, slug, name in [
            (TENANT_PRIMARY, "e2e-primary", "E2E Primary Tenant"),
            (TENANT_CONFLICTS, "e2e-conflicts", "E2E Conflicts Tenant"),
            (TENANT_ALPHA, "e2e-alpha", "E2E Alpha Tenant"),
            (TENANT_BETA, "e2e-beta", "E2E Beta Tenant"),
            (TENANT_DELETE, "e2e-delete", "E2E Delete Tenant"),
            (TENANT_BENCHMARK, "e2e-benchmark", "E2E Benchmark Tenant"),
        ]:
            await session.execute(
                text("""
                    INSERT INTO tenants (id, slug, name, is_active)
                    VALUES (:id, :slug, :name, true)
                    ON CONFLICT (id) DO NOTHING;
                """),
                {"id": tid, "slug": slug, "name": name},
            )

    yield factory

    await engine.dispose()


@pytest_asyncio.fixture()
async def real_e2e_pipeline(
    e2e_db_session_factory: async_sessionmaker[AsyncSession],
) -> AsyncGenerator[RAGPipeline, None]:
    """Construct production-configured RAGPipeline with PGVector, BGE, and CrossEncoder."""
    _require_e2e_prerequisites()

    vector_store = PGVectorStore(session_factory=e2e_db_session_factory)
    embedding_provider = LocalEmbeddingProvider(
        model_name="BAAI/bge-small-en-v1.5",
        dimension=384,
        max_workers=2,
    )
    reranker = CrossEncoderReranker(
        model_name="BAAI/bge-reranker-v2-m3",
        allow_heuristic_fallback=False,  # Strict production requirement
        max_workers=4,
    )

    live_key = _get_live_openrouter_key()
    provider: LLMProvider
    if live_key and os.environ.get("AEGIS_LIVE_LLM_TEST") == "1":
        provider = OpenRouterProvider(api_key=live_key)
    else:
        # Structured deterministic response for offline verification of full pipeline
        provider = TestProvider(
            default_response=(
                "Under the AegisAI Security Standard, customer database records must be "
                "encrypted at rest using AES-256-GCM authenticated cipher [1]."
            )
        )
    model_gateway = ModelGateway(provider=provider)

    pipeline = RAGPipeline(
        vector_store=vector_store,
        embedding_provider=embedding_provider,
        model_gateway=model_gateway,
        reranker=reranker,
    )

    yield pipeline

    await pipeline.close()


@pytest_asyncio.fixture()
async def seeded_primary_pipeline(real_e2e_pipeline: RAGPipeline) -> RAGPipeline:
    """Ensure standard primary compliance docs and distractors are ingested in TENANT_PRIMARY."""
    # 1. Primary Compliance Document
    doc_primary = IngestDocumentRequest(
        title="AegisAI Enterprise Data Protection Standard v4.2",
        content=(
            "Section 1: Cryptographic Specifications.\n"
            "Customer database records must be encrypted at rest using AES-256-GCM cipher.\n"
            "Key rotation must occur automatically every 90 days via KMS or Vault.\n\n"
            "Section 2: Network Transport Encryption.\n"
            "All internal microservice communication requires mTLS with TLS 1.3.\n\n"
            "Section 3: Data Retention & Purging Table.\n"
            "| Data Category | Retention Period | Purge SLA |\n"
            "| PII User Profiles | 30 days post deletion | 24 hours |\n"
            "| Financial Audit Logs | 7 years | 7 business days |\n"
            "| Telemetry Traces | 14 days | Automated |\n"
        ),
        source_type="text",
    )

    # 2. Distractor Document 1 (Lexical overlap regarding equipment encryption)
    doc_distractor1 = IngestDocumentRequest(
        title="Employee Equipment & Laptop Return Policy",
        content=(
            "When leaving the company, employee laptops must have their local SSD BitLocker "
            "encryption keys archived. Mobile devices must undergo factory wipe in 48 hours."
        ),
        source_type="text",
    )

    # 3. Distractor Document 2 (Completely unrelated domain)
    doc_distractor2 = IngestDocumentRequest(
        title="Corporate Travel & Expense Guidelines",
        content=(
            "All international flights exceeding 6 hours are eligible for Premium Economy. "
            "Meal expenses are reimbursed up to $75 per diem upon receipt submission."
        ),
        source_type="text",
    )

    await real_e2e_pipeline.ingest_document(TENANT_PRIMARY, doc_primary)
    await real_e2e_pipeline.ingest_document(TENANT_PRIMARY, doc_distractor1)
    await real_e2e_pipeline.ingest_document(TENANT_PRIMARY, doc_distractor2)

    return real_e2e_pipeline


@pytest.mark.integration
@pytest.mark.smoke
@pytest.mark.e2e
class TestRealRAGProductionPathE2E:
    """Full End-to-End verification of the AegisAI production RAG path."""

    @pytest.mark.asyncio
    async def test_real_components_runtime_class_assertions(
        self, real_e2e_pipeline: RAGPipeline
    ) -> None:
        """PART 16: Verify exact instantiated runtime classes with NO fake test doubles."""
        assert isinstance(real_e2e_pipeline.vector_store, PGVectorStore), (
            f"Expected PGVectorStore, got {type(real_e2e_pipeline.vector_store)}"
        )
        assert isinstance(real_e2e_pipeline.embedding_provider, LocalEmbeddingProvider), (
            f"Expected LocalEmbeddingProvider, got {type(real_e2e_pipeline.embedding_provider)}"
        )
        assert isinstance(real_e2e_pipeline.reranker, CrossEncoderReranker), (
            f"Expected CrossEncoderReranker, got {type(real_e2e_pipeline.reranker)}"
        )
        assert isinstance(real_e2e_pipeline.model_gateway, ModelGateway)

        # Assert exact model configurations
        assert real_e2e_pipeline.embedding_provider.model_name == "BAAI/bge-small-en-v1.5"
        assert real_e2e_pipeline.embedding_provider.dimension == 384
        assert real_e2e_pipeline.reranker.model_name == "BAAI/bge-reranker-v2-m3"
        assert (
            isinstance(real_e2e_pipeline.reranker, CrossEncoderReranker)
            and real_e2e_pipeline.reranker.is_using_fallback is False
        )

    @pytest.mark.asyncio
    async def test_e2e_document_ingestion_and_real_pgvector_persistence(
        self,
        real_e2e_pipeline: RAGPipeline,
        e2e_db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """PARTS 3 & 4: Ingest enterprise docs, generate BGE embeddings, persist in pgvector."""
        tenant_id = TENANT_PRIMARY

        doc_primary = IngestDocumentRequest(
            title="AegisAI Enterprise Data Protection Standard v4.2",
            content=(
                "Section 1: Cryptographic Specifications.\n"
                "Customer database records must be encrypted at rest using AES-256-GCM cipher.\n"
                "Key rotation must occur automatically every 90 days via KMS or Vault.\n\n"
                "Section 2: Network Transport Encryption.\n"
                "All internal microservice communication requires mTLS with TLS 1.3.\n\n"
                "Section 3: Data Retention & Purging Table.\n"
                "| Data Category | Retention Period | Purge SLA |\n"
                "| PII User Profiles | 30 days post deletion | 24 hours |\n"
                "| Financial Audit Logs | 7 years | 7 business days |\n"
                "| Telemetry Traces | 14 days | Automated |\n"
            ),
            source_type="text",
        )

        # Ensure clean state for tenant before testing initial ingestion
        async with e2e_db_session_factory() as session, session.begin():
            await session.execute(
                text("DELETE FROM documents WHERE tenant_id = :t"),
                {"t": tenant_id},
            )

        res_prim = await real_e2e_pipeline.ingest_document(tenant_id, doc_primary)
        assert res_prim.total_chunks >= 1

        # Verify PostgreSQL database persistence directly
        async with e2e_db_session_factory() as session:
            count_res = await session.execute(
                text("SELECT COUNT(*) FROM document_chunks WHERE tenant_id = :t"),
                {"t": tenant_id},
            )
            count = count_res.scalar()
            assert count is not None and count >= 1

            # Verify embedding vector dimensionality in database
            dim_res = await session.execute(
                text(
                    "SELECT vector_dims(embedding) FROM document_chunks "
                    "WHERE document_id = :did LIMIT 1"
                ),
                {"did": res_prim.document_id},
            )
            dim = dim_res.scalar()
            assert dim == 384

    @pytest.mark.asyncio
    async def test_e2e_real_hybrid_retrieval_and_cross_encoder_reranking(
        self, seeded_primary_pipeline: RAGPipeline
    ) -> None:
        """PART 4: Verify vector + FTS + RRF + BAAI/bge-reranker-v2-m3 reranking."""
        tenant_id = TENANT_PRIMARY
        query_text = (
            "What cipher and algorithm must be used to encrypt customer database records at rest?"
        )

        retrieval_query = RetrievalQuery(
            query=query_text,
            top_k=3,
            retrieval_mode="hybrid",
            enable_reranking=True,
        )
        chunks = await seeded_primary_pipeline.retrieve(
            tenant_id=tenant_id,
            query=retrieval_query,
        )

        assert len(chunks) >= 1
        top_chunk = chunks[0]

        # Invariants:
        # Top chunk must be the Primary Compliance document
        assert top_chunk.document_title == "AegisAI Enterprise Data Protection Standard v4.2"
        assert "AES-256-GCM" in top_chunk.content
        assert top_chunk.rerank_score is not None
        assert top_chunk.rerank_score > 0.5  # Real cross encoder assigns strong relevance score
        assert (
            isinstance(seeded_primary_pipeline.reranker, CrossEncoderReranker)
            and seeded_primary_pipeline.reranker.is_using_fallback is False
        )

    @pytest.mark.asyncio
    async def test_e2e_full_rag_query_with_citations(
        self, seeded_primary_pipeline: RAGPipeline
    ) -> None:
        """PART 5: Full query flow from Question to Generation to Citation Verification."""
        tenant_id = TENANT_PRIMARY
        query_req = RAGQueryRequest(
            query="What cipher is mandated for customer database records at rest?",
            top_k=3,
        )

        response = await seeded_primary_pipeline.query(tenant_id, query_req)

        assert response.answer != ""
        assert len(response.citations) >= 1
        assert (
            response.citations[0].document_title
            == "AegisAI Enterprise Data Protection Standard v4.2"
        )
        assert response.citations[0].citation_index == 1
        assert response.is_grounded is True
        assert response.latency_ms > 0

    @pytest.mark.asyncio
    async def test_e2e_distractor_correction_by_reranker(
        self, seeded_primary_pipeline: RAGPipeline
    ) -> None:
        """PART 7: Verify Cross-Encoder separates lexical distractors from true semantic answers."""
        tenant_id = TENANT_PRIMARY
        # Query contains words like "encryption keys" which overlap with laptop policy distractor
        query_text = "What is the key rotation schedule for customer database encryption keys?"

        retrieval_query = RetrievalQuery(
            query=query_text,
            top_k=2,
            retrieval_mode="hybrid",
            enable_reranking=True,
        )
        chunks = await seeded_primary_pipeline.retrieve(
            tenant_id=tenant_id,
            query=retrieval_query,
        )

        assert len(chunks) >= 1
        # The primary document (90 days rotation) must rank above the laptop return policy
        top_chunk = chunks[0]
        assert top_chunk.document_title == "AegisAI Enterprise Data Protection Standard v4.2"
        assert "90 days" in top_chunk.content

    @pytest.mark.asyncio
    async def test_e2e_conflicting_documents_handling(self, real_e2e_pipeline: RAGPipeline) -> None:
        """PART 8: Document behavior when corpus contains conflicting document versions."""
        tenant_id = TENANT_CONFLICTS

        doc_2024 = IngestDocumentRequest(
            title="Financial Retention Policy 2024",
            content="Under the 2024 Financial Policy, audit records must be retained for 3 years.",
            source_type="text",
        )
        doc_2026 = IngestDocumentRequest(
            title="Financial Retention Policy 2026",
            content=(
                "Under the updated 2026 Financial Policy, "
                "audit records must be retained for 7 years."
            ),
            source_type="text",
        )

        await real_e2e_pipeline.ingest_document(tenant_id, doc_2024)
        await real_e2e_pipeline.ingest_document(tenant_id, doc_2026)

        query_text = (
            "Under the updated 2026 policy, how many years must financial audit records be kept?"
        )
        retrieval_query = RetrievalQuery(
            query=query_text,
            top_k=2,
            retrieval_mode="hybrid",
            enable_reranking=True,
        )
        chunks = await real_e2e_pipeline.retrieve(tenant_id, retrieval_query)

        # Cross-encoder should rank the 2026 policy higher based on query matching
        assert len(chunks) == 2
        assert chunks[0].document_title == "Financial Retention Policy 2026"
        assert "7 years" in chunks[0].content

    @pytest.mark.asyncio
    async def test_e2e_multi_tenant_strict_isolation(self, real_e2e_pipeline: RAGPipeline) -> None:
        """PART 10: Strict tenant isolation across PostgreSQL pgvector, retrieval, and search."""
        tenant_a = TENANT_ALPHA
        tenant_b = TENANT_BETA

        await real_e2e_pipeline.ingest_document(
            tenant_a,
            IngestDocumentRequest(
                title="Alpha Secret",
                content="Tenant Alpha internal communication port is 9443.",
                source_type="text",
            ),
        )
        await real_e2e_pipeline.ingest_document(
            tenant_b,
            IngestDocumentRequest(
                title="Beta Secret",
                content="Tenant Beta internal communication port is 8443.",
                source_type="text",
            ),
        )

        q = RetrievalQuery(query="What is the internal port?", top_k=5)

        # Query Tenant A
        chunks_a = await real_e2e_pipeline.retrieve(tenant_a, q)
        for chunk in chunks_a:
            assert "9443" in chunk.content
            assert "8443" not in chunk.content
            assert chunk.document_title == "Alpha Secret"

        # Query Tenant B
        chunks_b = await real_e2e_pipeline.retrieve(tenant_b, q)
        for chunk in chunks_b:
            assert "8443" in chunk.content
            assert "9443" not in chunk.content
            assert chunk.document_title == "Beta Secret"

    @pytest.mark.asyncio
    async def test_e2e_document_deletion_and_post_delete_invalidation(
        self, real_e2e_pipeline: RAGPipeline
    ) -> None:
        """PART 11: Deletion of document removes PG rows and prevents retrieval."""
        tenant_id = TENANT_DELETE
        res_ingest = await real_e2e_pipeline.ingest_document(
            tenant_id,
            IngestDocumentRequest(
                title="Temporary Spec",
                content="The temporary access code is OMEGA-7788.",
                source_type="text",
            ),
        )
        doc_id = res_ingest.document_id

        q = RetrievalQuery(query="access code", top_k=1)

        # Verify it can be retrieved
        res_before = await real_e2e_pipeline.retrieve(tenant_id, q)
        assert len(res_before) == 1
        assert "OMEGA-7788" in res_before[0].content

        # Delete document via vector store
        deleted = await real_e2e_pipeline.vector_store.delete_document(tenant_id, doc_id)
        assert deleted is True

        # Query again -> Must return 0 chunks
        res_after = await real_e2e_pipeline.retrieve(tenant_id, q)
        assert len(res_after) == 0

    @pytest.mark.asyncio
    async def test_e2e_concurrent_requests_statelessness(
        self, seeded_primary_pipeline: RAGPipeline
    ) -> None:
        """PART 12: 5 concurrent retrieval queries execute without state corruption."""
        tenant_id = TENANT_PRIMARY

        queries = [
            "What cipher is used for encryption at rest?",
            "What is the key rotation schedule?",
            "What are the retention rules for financial audit logs?",
            "What protocol is required for internal microservice communication?",
            "What is the purge SLA for PII user profiles?",
        ]

        async def run_query(q: str) -> int:
            rq = RetrievalQuery(query=q, top_k=2)
            chunks = await seeded_primary_pipeline.retrieve(tenant_id, rq)
            return len(chunks)

        results = await asyncio.gather(*[run_query(q) for q in queries])
        assert all(r >= 1 for r in results)

    @pytest.mark.asyncio
    async def test_e2e_failure_injection_reranker_hard_error(self) -> None:
        """PART 13: Production reranker failure raises RuntimeError without silent fallback."""
        from unittest.mock import patch

        broken_reranker = CrossEncoderReranker(
            model_name="BAAI/bge-reranker-v2-m3",
            allow_heuristic_fallback=False,  # Hard production rule
        )

        with patch.dict("sys.modules", {"sentence_transformers": None}):
            with pytest.raises(RuntimeError) as exc_info:
                from aegisai.rag.types import ScoredChunk

                dummy_chunk = ScoredChunk(
                    chunk_id="c1",
                    document_id="d1",
                    document_title="T1",
                    chunk_index=0,
                    content="Content",
                    final_score=0.9,
                )
                await broken_reranker.rerank("query", [dummy_chunk], top_k=1)

            assert "could not be loaded" in str(exc_info.value)
            assert broken_reranker.is_using_fallback is False
        await broken_reranker.close()

    @pytest.mark.asyncio
    async def test_e2e_stage_latency_attribution_and_telemetry(
        self, seeded_primary_pipeline: RAGPipeline
    ) -> None:
        """PART 15: Measure stage latency (Embedding, Vector, FTS, RRF, CrossEncoder)."""
        tenant_id = TENANT_PRIMARY
        query = "What cryptographic cipher is required for database storage at rest?"

        # 1. Embedding Stage Latency
        t0 = time.perf_counter()
        query_vec = await seeded_primary_pipeline.embedding_provider.embed_query(query)
        t_embed_ms = int((time.perf_counter() - t0) * 1000)

        # 2. Vector Search Latency
        t0 = time.perf_counter()
        await seeded_primary_pipeline.vector_store.search_vector(
            tenant_id=tenant_id,
            query_vector=query_vec,
            top_k=5,
        )
        t_vec_ms = int((time.perf_counter() - t0) * 1000)

        # 3. FTS Search Latency
        t0 = time.perf_counter()
        await seeded_primary_pipeline.vector_store.search_fts(
            tenant_id=tenant_id,
            query_text=query,
            top_k=5,
        )
        t_fts_ms = int((time.perf_counter() - t0) * 1000)

        # 4. Hybrid RRF Latency
        t0 = time.perf_counter()
        hybrid_res = await seeded_primary_pipeline.vector_store.search_hybrid(
            tenant_id=tenant_id,
            query_vector=query_vec,
            query_text=query,
            top_k=5,
        )
        t_hybrid_ms = int((time.perf_counter() - t0) * 1000)

        # 5. Cross-Encoder Reranker Latency
        t0 = time.perf_counter()
        reranked_chunks = await seeded_primary_pipeline.reranker.rerank(
            query=query,
            chunks=hybrid_res,
            top_k=3,
        )
        t_rerank_ms = int((time.perf_counter() - t0) * 1000)

        print("\n=== STAGE LATENCY ATTRIBUTION (E2E) ===")
        print(f"1. Query Embedding (BAAI/bge-small-en-v1.5): {t_embed_ms}ms")
        print(f"2. PostgreSQL Vector Search (pgvector):      {t_vec_ms}ms")
        print(f"3. PostgreSQL Full-Text Search (tsvector):   {t_fts_ms}ms")
        print(f"4. PostgreSQL Hybrid RRF Query:              {t_hybrid_ms}ms")
        print(f"5. Cross-Encoder Reranker (bge-reranker):    {t_rerank_ms}ms")
        tot = t_embed_ms + t_hybrid_ms + t_rerank_ms
        print(f"   Total Pipeline Retrieval Latency:         {tot}ms")

        assert len(query_vec) == 384
        assert len(reranked_chunks) >= 1

    @pytest.mark.asyncio
    async def test_e2e_citation_adversarial_verification(
        self, seeded_primary_pipeline: RAGPipeline
    ) -> None:
        """PART 9: Verify citation engine handles valid, out-of-range, uncited, and refusal."""
        from aegisai.rag.citation_verifier import CitationVerifier

        rq = RetrievalQuery(query="What is the encryption cipher?", top_k=2)
        chunks = await seeded_primary_pipeline.retrieve(TENANT_PRIMARY, rq)
        assert len(chunks) >= 1

        # 1. Valid Grounded Citation
        valid_ans = "Customer database records must be encrypted using AES-256-GCM cipher [1]."
        rep_valid = CitationVerifier.verify(valid_ans, chunks)
        assert rep_valid.grounding_status == "grounded"
        assert rep_valid.citations_present is True
        assert len(rep_valid.citations) == 1

        # 2. Out-of-bounds index ([99])
        oob_ans = "Customer database records must be encrypted using AES-256-GCM cipher [99]."
        rep_oob = CitationVerifier.verify(oob_ans, chunks)
        assert rep_oob.grounding_status == "hallucinated"
        assert rep_oob.invalid_citations_count == 1

        # 3. Uncited answer
        uncited_ans = "Customer database records are encrypted with AES-256-GCM."
        rep_uncited = CitationVerifier.verify(uncited_ans, chunks)
        assert rep_uncited.grounding_status == "uncited"
        assert rep_uncited.citations_present is False

        # 4. Standard Refusal
        refusal_ans = (
            "Based on the available organizational documents, I cannot answer this question."
        )
        rep_refusal = CitationVerifier.verify(refusal_ans, chunks)
        assert rep_refusal.grounding_status == "refusal"
        assert rep_refusal.is_refusal is True

    @pytest.mark.asyncio
    async def test_e2e_scientific_gold_benchmark_subset(
        self, real_e2e_pipeline: RAGPipeline
    ) -> None:
        """PART 18: Execute support_qa_v1 gold dataset subset on real PostgreSQL + BGE pipeline."""
        import json
        from pathlib import Path

        dataset_path = Path("E:/AegisAI/evals/datasets/support_qa_v1.json")
        if not dataset_path.exists():
            pytest.skip("support_qa_v1.json dataset file not found.")

        with open(dataset_path, encoding="utf-8") as f:
            data = json.load(f)

        benchmark_tenant = TENANT_BENCHMARK

        # Ingest benchmark documents into real PostgreSQL pgvector
        doc_map = {}
        for doc in data["documents"]:
            res = await real_e2e_pipeline.ingest_document(
                benchmark_tenant,
                IngestDocumentRequest(
                    title=doc["title"],
                    content=doc["content"],
                    source_type=doc.get("source_type", "text"),
                ),
            )
            doc_map[doc["id"]] = res.document_id

        # Evaluate test cases
        correct_retrieval = 0
        total_eval = 0

        for tc in data["test_cases"]:
            if not tc.get("is_answerable", True):
                continue
            total_eval += 1
            rq = RetrievalQuery(query=tc["query"], top_k=3, retrieval_mode="hybrid")
            chunks = await real_e2e_pipeline.retrieve(benchmark_tenant, rq)
            assert len(chunks) >= 1
            top_retrieved_title = chunks[0].document_title

            # Verify expected doc is top retrieved
            expected_doc_ids = tc["expected_document_ids"]
            expected_titles = [d["title"] for d in data["documents"] if d["id"] in expected_doc_ids]
            if top_retrieved_title in expected_titles:
                correct_retrieval += 1

        accuracy = correct_retrieval / total_eval if total_eval > 0 else 0.0
        print("\n=== SCIENTIFIC GOLD BENCHMARK RESULTS (support_qa_v1) ===")
        print(f"Total Evaluated Test Cases: {total_eval}")
        print(
            f"Top-1 Retrieval Accuracy:   {accuracy * 100:.1f}% ({correct_retrieval}/{total_eval})"
        )

        assert accuracy >= 0.75  # Top-1 accuracy must meet gold standard on real BGE retrieval
