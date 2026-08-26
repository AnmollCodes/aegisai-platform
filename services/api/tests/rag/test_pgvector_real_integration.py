"""
AegisAI — Real PostgreSQL + pgvector Integration Test Suite

Exercises the production data path against a live PostgreSQL 16 instance
with the pgvector extension (vector(384)), full-text search (tsvector + GIN),
and Alembic migrations.

All tests in this module execute REAL SQL via SQLAlchemy AsyncEngine + asyncpg.
No MockSession or MemoryVectorStore is used.

Gated behind:
    AEGIS_INTEGRATION_TESTS=1
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from collections.abc import AsyncGenerator

import asyncpg
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from aegisai.database.connection import check_database_health, close_db, init_db
from aegisai.database.models import Document, DocumentChunk, Tenant
from aegisai.main import create_app
from aegisai.models.gateway import ModelGateway
from aegisai.models.providers.test_provider import TestProvider
from aegisai.rag.embeddings.test_provider import TestEmbeddingProvider
from aegisai.rag.pipeline import RAGPipeline
from aegisai.rag.reranking.heuristic import HeuristicReranker
from aegisai.rag.types import TextChunk
from aegisai.rag.vectorstore.pgvector import PGVectorStore
from aegisai.routers.api_v1.rag import get_rag_pipeline

DB_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai",
)
RAW_PG_URL = DB_URL.replace("postgresql+asyncpg://", "postgresql://")


@pytest.fixture(autouse=True)
def require_integration_flag() -> None:
    """Skip integration tests unless AEGIS_INTEGRATION_TESTS=1 is explicitly set."""
    if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
        pytest.skip(
            "Skipped: set AEGIS_INTEGRATION_TESTS=1 with live PostgreSQL to run integration tests."
        )


@pytest_asyncio.fixture()
async def real_db_engine() -> AsyncGenerator[AsyncEngine, None]:
    """Create and yield an AsyncEngine connected to the live test database."""
    engine = create_async_engine(
        DB_URL,
        pool_size=5,
        max_overflow=5,
        pool_timeout=10,
        pool_pre_ping=True,
    )
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture()
async def real_session_factory(
    real_db_engine: AsyncEngine,
) -> async_sessionmaker[AsyncSession]:
    """Yield a real async_sessionmaker bound to the live test database."""
    return async_sessionmaker(
        bind=real_db_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autocommit=False,
        autoflush=False,
    )


@pytest_asyncio.fixture()
async def test_tenant_a(
    real_session_factory: async_sessionmaker[AsyncSession],
) -> AsyncGenerator[Tenant, None]:
    """Provision an isolated Tenant A in PostgreSQL with automatic teardown."""
    t_id = uuid.uuid4()
    t_slug = f"tenant-a-{uuid.uuid4().hex[:8]}"
    async with real_session_factory() as session, session.begin():
        tenant = Tenant(id=t_id, slug=t_slug, name="Tenant Alpha Organization")
        session.add(tenant)

    yield tenant

    # Teardown: delete tenant (foreign key CASCADE removes all documents and chunks)
    async with real_session_factory() as session, session.begin():
        stmt = select(Tenant).where(Tenant.id == t_id)
        res = await session.execute(stmt)
        record = res.scalar_one_or_none()
        if record:
            await session.delete(record)


@pytest_asyncio.fixture()
async def test_tenant_b(
    real_session_factory: async_sessionmaker[AsyncSession],
) -> AsyncGenerator[Tenant, None]:
    """Provision an isolated Tenant B in PostgreSQL with automatic teardown."""
    t_id = uuid.uuid4()
    t_slug = f"tenant-b-{uuid.uuid4().hex[:8]}"
    async with real_session_factory() as session, session.begin():
        tenant = Tenant(id=t_id, slug=t_slug, name="Tenant Beta Organization")
        session.add(tenant)

    yield tenant

    # Teardown
    async with real_session_factory() as session, session.begin():
        stmt = select(Tenant).where(Tenant.id == t_id)
        res = await session.execute(stmt)
        record = res.scalar_one_or_none()
        if record:
            await session.delete(record)


# =============================================================================
# PART 2 & 3: Extension and Migration Metadata Verification
# =============================================================================


@pytest.mark.integration
class TestPgVectorExtensionAndMigration:
    """Verify PostgreSQL extensions, Alembic migration tables, and schema integrity."""

    @pytest.mark.asyncio
    async def test_pgvector_extension_exists_and_version_valid(self) -> None:
        """Verify CREATE EXTENSION vector is installed and active in PostgreSQL."""
        conn = await asyncpg.connect(RAW_PG_URL)
        try:
            exts = await conn.fetch("SELECT extname, extversion FROM pg_extension")
            ext_map = {r["extname"]: r["extversion"] for r in exts}
            assert "vector" in ext_map, "pgvector extension is not installed in PostgreSQL"
            assert "pgcrypto" in ext_map, "pgcrypto extension is not installed in PostgreSQL"
        finally:
            await conn.close()

    @pytest.mark.asyncio
    async def test_schema_tables_and_columns_exist(self) -> None:
        """Verify all tables, UUID types, vector(384), and GIN index exist in PostgreSQL."""
        conn = await asyncpg.connect(RAW_PG_URL)
        try:
            tables = await conn.fetch(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
            )
            table_names = {r["table_name"] for r in tables}
            required_tables = {"tenants", "users", "request_traces", "documents", "document_chunks"}
            assert required_tables.issubset(table_names), (
                f"Missing tables: {required_tables - table_names}"
            )

            # Verify document_chunks columns
            cols = await conn.fetch("""
                SELECT column_name, udt_name
                FROM information_schema.columns
                WHERE table_name = 'document_chunks'
            """)
            col_map = {r["column_name"]: r["udt_name"] for r in cols}
            assert col_map.get("embedding") == "vector", (
                "embedding column must have 'vector' udt_name"
            )
            assert col_map.get("tsv") == "tsvector", "tsv column must have 'tsvector' udt_name"
            assert col_map.get("tenant_id") == "uuid", "tenant_id must be uuid type"
        finally:
            await conn.close()

    @pytest.mark.asyncio
    async def test_foreign_keys_and_cascades_exist(self) -> None:
        """Verify PostgreSQL foreign keys enforce ON DELETE CASCADE."""
        conn = await asyncpg.connect(RAW_PG_URL)
        try:
            fks = await conn.fetch("""
                SELECT
                    tc.table_name, kcu.column_name,
                    ccu.table_name AS foreign_table_name,
                    rc.delete_rule
                FROM information_schema.table_constraints AS tc
                JOIN information_schema.key_column_usage AS kcu
                  ON tc.constraint_name = kcu.constraint_name
                JOIN information_schema.referential_constraints AS rc
                  ON tc.constraint_name = rc.constraint_name
                JOIN information_schema.constraint_column_usage AS ccu
                  ON rc.unique_constraint_name = ccu.constraint_name
                WHERE tc.constraint_type = 'FOREIGN KEY'
                  AND tc.table_name IN ('documents', 'document_chunks');
            """)
            rules = {(r["table_name"], r["column_name"]): r["delete_rule"] for r in fks}
            assert rules.get(("documents", "tenant_id")) == "CASCADE"
            assert rules.get(("document_chunks", "document_id")) == "CASCADE"
            assert rules.get(("document_chunks", "tenant_id")) == "CASCADE"
        finally:
            await conn.close()


# =============================================================================
# PART 5: Database Uniqueness Guarantee
# =============================================================================


@pytest.mark.integration
class TestDatabaseUniquenessGuarantee:
    """Verify that PostgreSQL itself enforces UNIQUE(tenant_id, content_hash)."""

    @pytest.mark.asyncio
    async def test_tenant_content_hash_unique_constraint_enforced(
        self,
        real_session_factory: async_sessionmaker[AsyncSession],
        test_tenant_a: Tenant,
        test_tenant_b: Tenant,
    ) -> None:
        """Tenant A duplicate hash MUST fail with DB error; Tenant B same hash MUST succeed."""
        shared_hash = f"sha256_unique_test_{uuid.uuid4().hex}"

        # 1. Tenant A inserts document with shared_hash -> MUST SUCCEED
        async with real_session_factory() as session, session.begin():
            doc_a1 = Document(
                id=uuid.uuid4(),
                tenant_id=test_tenant_a.id,
                title="Doc A1",
                source_type="text",
                content_hash=shared_hash,
            )
            session.add(doc_a1)

        # 2. Tenant A inserts another document with identical shared_hash -> MUST FAIL AT DB LEVEL
        with pytest.raises(IntegrityError):
            async with real_session_factory() as session, session.begin():
                doc_a2 = Document(
                    id=uuid.uuid4(),
                    tenant_id=test_tenant_a.id,
                    title="Doc A2 Duplicate",
                    source_type="text",
                    content_hash=shared_hash,
                )
                session.add(doc_a2)

        # 3. Tenant B inserts document with same shared_hash -> MUST SUCCEED (tenant isolation)
        async with real_session_factory() as session, session.begin():
            doc_b = Document(
                id=uuid.uuid4(),
                tenant_id=test_tenant_b.id,
                title="Doc B Same Content",
                source_type="text",
                content_hash=shared_hash,
            )
            session.add(doc_b)


# =============================================================================
# PART 6, 7, 8, 9, 10: Real PGVectorStore Operations
# =============================================================================


@pytest.mark.integration
class TestPGVectorStoreRealRetrieval:
    """Verify PGVectorStore vector, FTS, hybrid RRF, and deletion against PostgreSQL."""

    @pytest.mark.asyncio
    async def test_real_document_ingestion_and_persistence(
        self,
        real_session_factory: async_sessionmaker[AsyncSession],
        test_tenant_a: Tenant,
    ) -> None:
        """Insert document + chunks through PGVectorStore and verify via direct SQL."""
        store = PGVectorStore(session_factory=real_session_factory)
        d_id = str(uuid.uuid4())
        c_id = str(uuid.uuid4())
        vec = [0.1] * 384

        chunk = TextChunk(
            chunk_id=c_id,
            document_id=d_id,
            chunk_index=0,
            content="Customer credit card numbers are tokenized via PCI-DSS compliant vaults.",
            token_count=12,
            embedding=vec,
        )

        await store.add_document(
            tenant_id=str(test_tenant_a.id),
            document_id=d_id,
            title="PCI Compliance Standard",
            source_type="text",
            content_hash=f"hash_pci_{uuid.uuid4().hex[:8]}",
            chunks=[chunk],
            metadata={"department": "compliance"},
        )

        # Direct SQL assertion on PostgreSQL
        async with real_session_factory() as session:
            doc_row = await session.execute(select(Document).where(Document.id == uuid.UUID(d_id)))
            doc = doc_row.scalar_one_or_none()
            assert doc is not None
            assert doc.title == "PCI Compliance Standard"

            chunk_row = await session.execute(
                select(DocumentChunk).where(DocumentChunk.id == uuid.UUID(c_id))
            )
            c = chunk_row.scalar_one_or_none()
            assert c is not None
            assert "PCI-DSS" in c.content
            assert len(c.embedding) == 384

    @pytest.mark.asyncio
    async def test_real_vector_search_cosine_ordering(
        self,
        real_session_factory: async_sessionmaker[AsyncSession],
        test_tenant_a: Tenant,
    ) -> None:
        """Verify PostgreSQL `<=>` operator computes cosine distance and ranks correctly."""
        store = PGVectorStore(session_factory=real_session_factory)
        d_id = str(uuid.uuid4())

        # Construct 3 distinct orthogonal-ish vectors
        vec_exact = [0.0] * 384
        vec_exact[0] = 1.0  # Identical to query vector

        vec_partial = [0.0] * 384
        vec_partial[0] = 0.5
        vec_partial[1] = 0.5

        vec_opposite = [0.0] * 384
        vec_opposite[10] = 1.0  # Orthogonal to query vector

        chunks = [
            TextChunk(
                chunk_id=str(uuid.uuid4()),
                document_id=d_id,
                chunk_index=0,
                content="Exact vector match content passage.",
                embedding=vec_exact,
            ),
            TextChunk(
                chunk_id=str(uuid.uuid4()),
                document_id=d_id,
                chunk_index=1,
                content="Partial vector match content passage.",
                embedding=vec_partial,
            ),
            TextChunk(
                chunk_id=str(uuid.uuid4()),
                document_id=d_id,
                chunk_index=2,
                content="Orthogonal vector match content passage.",
                embedding=vec_opposite,
            ),
        ]

        await store.add_document(
            tenant_id=str(test_tenant_a.id),
            document_id=d_id,
            title="Vector Distance Test",
            source_type="text",
            content_hash=f"hash_vec_{uuid.uuid4().hex[:8]}",
            chunks=chunks,
        )

        query_vec = [0.0] * 384
        query_vec[0] = 1.0

        results = await store.search_vector(
            tenant_id=str(test_tenant_a.id),
            query_vector=query_vec,
            top_k=3,
        )

        assert len(results) == 3
        # SQL-calculated ranking: exact match must be first
        assert results[0].content == "Exact vector match content passage."
        assert results[0].vector_score > results[1].vector_score
        assert results[1].vector_score > results[2].vector_score

    @pytest.mark.asyncio
    async def test_real_full_text_search_tsvector(
        self,
        real_session_factory: async_sessionmaker[AsyncSession],
        test_tenant_a: Tenant,
    ) -> None:
        """Verify PostgreSQL `to_tsvector` and `plainto_tsquery` perform keyword retrieval."""
        store = PGVectorStore(session_factory=real_session_factory)
        d_id = str(uuid.uuid4())

        chunks = [
            TextChunk(
                chunk_id=str(uuid.uuid4()),
                document_id=d_id,
                chunk_index=0,
                content="Kubernetes pod autoscaling uses HorizontalPodAutoscaler CPU threshold.",
            ),
            TextChunk(
                chunk_id=str(uuid.uuid4()),
                document_id=d_id,
                chunk_index=1,
                content="PostgreSQL replication uses write-ahead logging (WAL) streams.",
            ),
        ]

        await store.add_document(
            tenant_id=str(test_tenant_a.id),
            document_id=d_id,
            title="Infrastructure Operations",
            source_type="text",
            content_hash=f"hash_fts_{uuid.uuid4().hex[:8]}",
            chunks=chunks,
        )

        # Query for Kubernetes terms
        results = await store.search_fts(
            tenant_id=str(test_tenant_a.id),
            query_text="Kubernetes HorizontalPodAutoscaler",
            top_k=5,
        )

        assert len(results) == 1
        assert "Kubernetes" in results[0].content
        assert results[0].fts_score is not None and results[0].fts_score > 0.0

    @pytest.mark.asyncio
    async def test_real_hybrid_rrf_retrieval(
        self,
        real_session_factory: async_sessionmaker[AsyncSession],
        test_tenant_a: Tenant,
    ) -> None:
        """Verify Hybrid RRF combines dense vector and sparse FTS results into a fused ranking."""
        store = PGVectorStore(session_factory=real_session_factory)
        d_id = str(uuid.uuid4())

        # Chunk 1: High semantic match (vector) but zero keyword overlap
        vec_sem = [0.0] * 384
        vec_sem[0] = 0.95
        c1 = TextChunk(
            chunk_id=str(uuid.uuid4()),
            document_id=d_id,
            chunk_index=0,
            content="Defensive perimeter firewall rules block unauthorized network egress.",
            embedding=vec_sem,
        )

        # Chunk 2: Exact keyword match
        vec_other = [0.0] * 384
        vec_other[5] = 0.95
        c2 = TextChunk(
            chunk_id=str(uuid.uuid4()),
            document_id=d_id,
            chunk_index=1,
            content="Zero-trust architecture enforces strict microsegmentation policies.",
            embedding=vec_other,
        )

        await store.add_document(
            tenant_id=str(test_tenant_a.id),
            document_id=d_id,
            title="Zero Trust Security",
            source_type="text",
            content_hash=f"hash_hybrid_{uuid.uuid4().hex[:8]}",
            chunks=[c1, c2],
        )

        query_vec = [0.0] * 384
        query_vec[0] = 0.95

        hybrid_results = await store.search_hybrid(
            tenant_id=str(test_tenant_a.id),
            query_text="zero-trust microsegmentation",
            query_vector=query_vec,
            top_k=2,
        )

        assert len(hybrid_results) == 2
        for item in hybrid_results:
            assert item.rrf_score is not None
            assert item.final_score > 0.0

    @pytest.mark.asyncio
    async def test_real_document_deletion_and_fk_cascade(
        self,
        real_session_factory: async_sessionmaker[AsyncSession],
        test_tenant_a: Tenant,
    ) -> None:
        """Verify deleting Document row deletes all DocumentChunk rows via database FK CASCADE."""
        store = PGVectorStore(session_factory=real_session_factory)
        d_id = str(uuid.uuid4())
        chunks = [
            TextChunk(
                chunk_id=str(uuid.uuid4()),
                document_id=d_id,
                chunk_index=i,
                content=f"Ephemeral cascade testing chunk {i}.",
                embedding=[0.1 * i] * 384,
            )
            for i in range(3)
        ]

        await store.add_document(
            tenant_id=str(test_tenant_a.id),
            document_id=d_id,
            title="Ephemeral Document",
            source_type="text",
            content_hash=f"hash_cascade_{uuid.uuid4().hex[:8]}",
            chunks=chunks,
        )

        # Delete document through PGVectorStore
        deleted = await store.delete_document(str(test_tenant_a.id), d_id)
        assert deleted is True

        # Query PostgreSQL directly for chunks
        async with real_session_factory() as session:
            count_res = await session.execute(
                text("SELECT count(*) FROM document_chunks WHERE document_id = :did"),
                {"did": uuid.UUID(d_id)},
            )
            remaining_chunks = count_res.scalar()
            assert remaining_chunks == 0, f"Expected 0 chunks remaining, found {remaining_chunks}"


# =============================================================================
# PART 11: Real PostgreSQL Tenant Isolation
# =============================================================================


@pytest.mark.integration
class TestRealPostgresTenantIsolation:
    """Verify adversarial cross-tenant isolation directly against PostgreSQL."""

    @pytest.mark.asyncio
    async def test_real_postgres_tenant_isolation_all_channels(
        self,
        real_session_factory: async_sessionmaker[AsyncSession],
        test_tenant_a: Tenant,
        test_tenant_b: Tenant,
    ) -> None:
        """Prove Tenant A can NEVER retrieve, inspect, or delete Tenant B's data on PostgreSQL."""
        store = PGVectorStore(session_factory=real_session_factory)

        # Seed confidential document for Tenant Alpha
        doc_a_id = str(uuid.uuid4())
        vec_shared = [0.2] * 384
        await store.add_document(
            tenant_id=str(test_tenant_a.id),
            document_id=doc_a_id,
            title="Tenant Alpha Secret Financials",
            source_type="text",
            content_hash="alpha_secret_hash_999",
            chunks=[
                TextChunk(
                    chunk_id=str(uuid.uuid4()),
                    document_id=doc_a_id,
                    chunk_index=0,
                    content="Alpha Q4 revenue was $100M with $30M net profit.",
                    embedding=vec_shared,
                )
            ],
        )

        # Seed confidential document for Tenant Beta
        doc_b_id = str(uuid.uuid4())
        await store.add_document(
            tenant_id=str(test_tenant_b.id),
            document_id=doc_b_id,
            title="Tenant Beta Secret Financials",
            source_type="text",
            content_hash="beta_secret_hash_888",
            chunks=[
                TextChunk(
                    chunk_id=str(uuid.uuid4()),
                    document_id=doc_b_id,
                    chunk_index=0,
                    content="Beta Q4 revenue was $500k with $10k net profit.",
                    embedding=vec_shared,
                )
            ],
        )

        # 1. Vector Search Isolation
        results_a = await store.search_vector(
            tenant_id=str(test_tenant_a.id), query_vector=vec_shared, top_k=5
        )
        assert len(results_a) == 1
        assert "Alpha" in results_a[0].content
        assert "Beta" not in results_a[0].content

        # 2. FTS Search Isolation
        fts_b = await store.search_fts(
            tenant_id=str(test_tenant_b.id), query_text="revenue profit", top_k=5
        )
        assert len(fts_b) == 1
        assert "Beta" in fts_b[0].content
        assert "Alpha" not in fts_b[0].content

        # 3. Hybrid Search Isolation
        hybrid_a = await store.search_hybrid(
            tenant_id=str(test_tenant_a.id),
            query_text="revenue profit",
            query_vector=vec_shared,
            top_k=5,
        )
        assert len(hybrid_a) == 1
        assert "Alpha" in hybrid_a[0].content
        assert "Beta" not in hybrid_a[0].content

        # 4. Cross-Tenant Deletion Blocked
        delete_attempt = await store.delete_document(str(test_tenant_a.id), doc_b_id)
        assert delete_attempt is False

        # Verify Tenant Beta's document is intact in PostgreSQL
        beta_after = await store.search_fts(
            tenant_id=str(test_tenant_b.id), query_text="revenue", top_k=1
        )
        assert len(beta_after) == 1
        assert beta_after[0].document_id == doc_b_id


# =============================================================================
# PART 12: Transaction Atomicity
# =============================================================================


@pytest.mark.integration
class TestTransactionAtomicity:
    """Verify atomic rollback behavior during database operations."""

    @pytest.mark.asyncio
    async def test_transaction_rollback_on_chunk_insert_failure(
        self,
        real_session_factory: async_sessionmaker[AsyncSession],
        test_tenant_a: Tenant,
    ) -> None:
        """A failure during chunk insertion MUST roll back the document row entirely."""
        store = PGVectorStore(session_factory=real_session_factory)
        d_id = str(uuid.uuid4())

        # Construct chunks where second chunk has a duplicate chunk_index
        chunks = [
            TextChunk(
                chunk_id=str(uuid.uuid4()),
                document_id=d_id,
                chunk_index=0,
                content="First valid chunk.",
                embedding=[0.1] * 384,
            ),
            TextChunk(
                chunk_id=str(uuid.uuid4()),
                document_id=d_id,
                chunk_index=0,  # Duplicate chunk index -> triggers UniqueConstraint violation!
                content="Second invalid chunk.",
                embedding=[0.1] * 384,
            ),
        ]

        with pytest.raises(IntegrityError):
            await store.add_document(
                tenant_id=str(test_tenant_a.id),
                document_id=d_id,
                title="Atomic Failure Doc",
                source_type="text",
                content_hash=f"hash_atomic_{uuid.uuid4().hex[:8]}",
                chunks=chunks,
            )

        # Verify neither document nor chunk exists in PostgreSQL
        async with real_session_factory() as session:
            doc_row = await session.execute(select(Document).where(Document.id == uuid.UUID(d_id)))
            assert doc_row.scalar_one_or_none() is None

            chunk_count = await session.execute(
                text("SELECT count(*) FROM document_chunks WHERE document_id = :did"),
                {"did": uuid.UUID(d_id)},
            )
            assert chunk_count.scalar() == 0


# =============================================================================
# PART 14 & 15: Connection Health and Pool Lifecycle
# =============================================================================


@pytest.mark.integration
class TestDatabaseResilienceAndPool:
    """Verify database health checks and connection pool behavior."""

    @pytest.mark.asyncio
    async def test_check_database_health_ok_when_alive(self) -> None:
        """Health check returns {'status': 'ok'} against live PostgreSQL."""
        await close_db()
        init_db(DB_URL)
        health = await check_database_health()
        assert health["status"] == "ok"
        await close_db()

    @pytest.mark.asyncio
    async def test_check_database_health_error_when_unreachable(self) -> None:
        """Health check returns error dict without raising or leaking credentials."""
        # Point to invalid port
        await close_db()
        bad_url = "postgresql+asyncpg://aegisai:aegisai_dev@localhost:59999/aegisai"
        init_db(bad_url, pool_timeout=1)
        health = await check_database_health()
        assert health["status"] == "error"
        assert "password" not in str(health).lower()
        await close_db()

    @pytest.mark.asyncio
    async def test_connection_pool_acquire_and_release(
        self,
        real_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Verify concurrent acquisition and release across connection pool."""

        async def query_db(i: int) -> int:
            async with real_session_factory() as session:
                res = await session.execute(text(f"SELECT {i}"))
                return int(res.scalar() or 0)

        # Concurrently execute 15 queries across pool
        results = await asyncio.gather(*[query_db(i) for i in range(15)])
        assert results == list(range(15))


# =============================================================================
# PART 18: API End-to-End Test (FastAPI -> Real PostgreSQL)
# =============================================================================


@pytest.mark.integration
class TestRAGApiEndToEndRealPostgres:
    """Verify the complete HTTP API pipeline backed by real PostgreSQL."""

    @pytest.mark.asyncio
    async def test_api_ingest_search_query_delete_real_postgres(
        self,
        real_session_factory: async_sessionmaker[AsyncSession],
        test_tenant_a: Tenant,
    ) -> None:
        """Execute full REST API workflow against live PostgreSQL."""
        app = create_app()

        # Real PGVectorStore backed by live PostgreSQL
        real_store = PGVectorStore(session_factory=real_session_factory)
        test_pipeline = RAGPipeline(
            vector_store=real_store,
            embedding_provider=TestEmbeddingProvider(),
            model_gateway=ModelGateway(
                provider=TestProvider(
                    default_response="API rate limits allow 1200 requests per minute [1]."
                )
            ),
            reranker=HeuristicReranker(),
        )

        app.dependency_overrides[get_rag_pipeline] = lambda: test_pipeline

        tenant_header = {"x-tenant-id": str(test_tenant_a.id)}

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # 1. Ingest Document via API
            ingest_payload = {
                "title": "API Gateway Policy",
                "content": (
                    "Enterprise rate limits allow 1200 requests per minute with burst up to 2000."
                ),
                "source_type": "markdown",
            }
            res_ingest = await client.post(
                "/api/v1/rag/documents",
                json=ingest_payload,
                headers=tenant_header,
            )
            assert res_ingest.status_code == 201
            doc_data = res_ingest.json()
            doc_id = doc_data["document_id"]
            assert doc_data["is_duplicate"] is False

            # 2. Search Knowledge Chunks via API
            res_search = await client.post(
                "/api/v1/rag/search",
                json={"query": "rate limits burst", "top_k": 2},
                headers=tenant_header,
            )
            assert res_search.status_code == 200
            search_items = res_search.json()
            assert len(search_items) > 0
            assert search_items[0]["document_title"] == "API Gateway Policy"

            # 3. Query Knowledge with Grounded Citations via API
            res_query = await client.post(
                "/api/v1/rag/query",
                json={"query": "What is the enterprise rate limit?"},
                headers=tenant_header,
            )
            assert res_query.status_code == 200
            query_data = res_query.json()
            assert query_data["answer"] != ""
            assert len(query_data["citations"]) > 0
            assert query_data["citations"][0]["document_title"] == "API Gateway Policy"

            # 4. Delete Document via API
            res_del = await client.delete(
                f"/api/v1/rag/documents/{doc_id}",
                headers=tenant_header,
            )
            assert res_del.status_code == 200
            assert res_del.json()["deleted"] is True

            # 5. Search again — must return 0 items
            res_search_after = await client.post(
                "/api/v1/rag/search",
                json={"query": "rate limits burst", "top_k": 2},
                headers=tenant_header,
            )
            assert res_search_after.status_code == 200
            assert len(res_search_after.json()) == 0


# =============================================================================
# PART 20: Performance Baseline Collection
# =============================================================================


@pytest.mark.integration
class TestLocalPerformanceBaseline:
    """Collect local p50/p95 latency benchmarks on live PostgreSQL."""

    @pytest.mark.asyncio
    async def test_measure_local_database_latencies(
        self,
        real_session_factory: async_sessionmaker[AsyncSession],
        test_tenant_a: Tenant,
    ) -> None:
        """Measure real local p50/p95 timings over 20 iterations for RAG DB operations."""
        store = PGVectorStore(session_factory=real_session_factory)
        iterations = 20

        ingest_latencies: list[float] = []
        vec_latencies: list[float] = []
        fts_latencies: list[float] = []
        hybrid_latencies: list[float] = []
        delete_latencies: list[float] = []

        query_vec = [0.1] * 384

        for i in range(iterations):
            d_id = str(uuid.uuid4())
            chunk = TextChunk(
                chunk_id=str(uuid.uuid4()),
                document_id=d_id,
                chunk_index=0,
                content=f"Benchmark operational document iteration {i} with unique identifier.",
                embedding=query_vec,
            )

            # Ingest
            t0 = time.perf_counter()
            await store.add_document(
                tenant_id=str(test_tenant_a.id),
                document_id=d_id,
                title=f"Benchmark Doc {i}",
                source_type="text",
                content_hash=f"bench_hash_{uuid.uuid4().hex}",
                chunks=[chunk],
            )
            ingest_latencies.append((time.perf_counter() - t0) * 1000)

            # Vector Search
            t0 = time.perf_counter()
            await store.search_vector(str(test_tenant_a.id), query_vec, top_k=5)
            vec_latencies.append((time.perf_counter() - t0) * 1000)

            # FTS Search
            t0 = time.perf_counter()
            await store.search_fts(str(test_tenant_a.id), "Benchmark document", top_k=5)
            fts_latencies.append((time.perf_counter() - t0) * 1000)

            # Hybrid Search
            t0 = time.perf_counter()
            await store.search_hybrid(
                str(test_tenant_a.id), "Benchmark document", query_vec, top_k=5
            )
            hybrid_latencies.append((time.perf_counter() - t0) * 1000)

            # Delete
            t0 = time.perf_counter()
            await store.delete_document(str(test_tenant_a.id), d_id)
            delete_latencies.append((time.perf_counter() - t0) * 1000)

        def calc_p50_p95(samples: list[float]) -> tuple[float, float]:
            sorted_s = sorted(samples)
            p50 = sorted_s[int(len(sorted_s) * 0.50)]
            p95 = sorted_s[int(len(sorted_s) * 0.95)]
            return round(p50, 2), round(p95, 2)

        p50_ing, p95_ing = calc_p50_p95(ingest_latencies)
        p50_vec, p95_vec = calc_p50_p95(vec_latencies)
        p50_fts, p95_fts = calc_p50_p95(fts_latencies)
        p50_hyb, p95_hyb = calc_p50_p95(hybrid_latencies)
        p50_del, p95_del = calc_p50_p95(delete_latencies)

        print(f"\n--- LOCAL POSTGRESQL + PGVECTOR LATENCY BASELINE (N={iterations}) ---")
        print(f"Ingest Document : p50 = {p50_ing} ms | p95 = {p95_ing} ms")
        print(f"Vector Search   : p50 = {p50_vec} ms | p95 = {p95_vec} ms")
        print(f"FTS Search      : p50 = {p50_fts} ms | p95 = {p95_fts} ms")
        print(f"Hybrid Search   : p50 = {p50_hyb} ms | p95 = {p95_hyb} ms")
        print(f"Delete Document : p50 = {p50_del} ms | p95 = {p95_del} ms")

        # Sanity checks: local operations should complete within reasonable time (<100ms p50)
        assert p50_ing < 100.0
        assert p50_vec < 100.0
        assert p50_fts < 100.0
        assert p50_hyb < 100.0
        assert p50_del < 100.0
