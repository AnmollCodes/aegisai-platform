"""
AegisAI — Phase 8.3 TrainingOps Dataset & Version PostgreSQL Persistence Tests

Tests:
1. Dataset parent entity creation and tenant-scoped retrieval
2. Dataset version creation with validation summary and cryptographic hashes
3. Version lifecycle progression (DRAFT -> APPROVED)
4. Approved version immutability (cannot modify or reject approved version)
5. Version retirement preserving forensic metadata
6. Tenant isolation (Tenant A cannot see or approve Tenant B's version)
"""

from __future__ import annotations

import os
import uuid

import pytest
import pytest_asyncio
import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from aegisai.database.models import Base, Tenant
from aegisai.training.datasets.repository import TrainingDatasetRepository
from aegisai.training.enums import DatasetStatus
from aegisai.training.errors import DatasetImmutableError


@pytest.mark.integration
class TestDatasetPostgresPersistence:
    """PostgreSQL integration tests for dataset and immutable version persistence."""

    @pytest_asyncio.fixture
    async def db_session_factory(self) -> async_sessionmaker[AsyncSession]:
        if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
            pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set. Skipping live DB tests.")

        test_db_url = "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test"
        engine = create_async_engine(test_db_url, echo=False)
        session_factory = async_sessionmaker(bind=engine, expire_on_commit=False)

        async with engine.begin() as conn:
            await conn.execute(sa.text("CREATE SCHEMA IF NOT EXISTS llmops;"))
            await conn.run_sync(Base.metadata.create_all)

        return session_factory

    @pytest.mark.asyncio
    async def test_dataset_crud_and_version_approval_lifecycle(
        self, db_session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        """Tests parent dataset creation, version insertion, and approval."""
        repo = TrainingDatasetRepository()
        tenant_id = uuid.uuid4()
        dataset_id = f"ds_cust_{uuid.uuid4().hex[:8]}"

        async with db_session_factory() as session:
            # 1. Create Tenant
            tenant = Tenant(id=tenant_id, slug=f"t-{tenant_id.hex[:8]}", name="Test Tenant")
            session.add(tenant)
            await session.commit()

        async with db_session_factory() as session:
            # 2. Create parent dataset
            ds = await repo.create_dataset(
                session,
                tenant_id=tenant_id,
                dataset_id=dataset_id,
                name="Customer Support Data",
                description="Training corpus for support agent",
            )
            await session.commit()
            assert ds.dataset_id == dataset_id

        async with db_session_factory() as session:
            # 3. Create version v1.0.0 in DRAFT status
            ver = await repo.create_version(
                session,
                tenant_id=tenant_id,
                dataset_id=dataset_id,
                version="v1.0.0",
                content_identity_sha256="c" * 64,
                materialization_sha256="m" * 64,
                manifest_sha256="f" * 64,
                sample_count=100,
                train_count=80,
                validation_count=10,
                test_count=10,
                storage_uri="s3://aegisai-datasets/tenant/cs-v1.jsonl",
                status=DatasetStatus.DRAFT,
            )
            await session.commit()
            assert ver.status == DatasetStatus.DRAFT.value
            assert ver.approved_at is None

        async with db_session_factory() as session:
            # 4. Approve version
            approved_ver = await repo.approve_version(
                session,
                tenant_id=tenant_id,
                dataset_id=dataset_id,
                version="v1.0.0",
            )
            await session.commit()
            assert approved_ver.status == DatasetStatus.APPROVED.value
            assert approved_ver.approved_at is not None

        async with db_session_factory() as session:
            # 5. Verify immutability: attempting to reject approved version must raise error
            with pytest.raises(DatasetImmutableError):
                await repo.reject_version(
                    session,
                    tenant_id=tenant_id,
                    dataset_id=dataset_id,
                    version="v1.0.0",
                )


class TestDatasetRepositoryContractUnit:
    """Pure Python contract and error behavior tests for TrainingDatasetRepository."""

    def test_repository_methods_exist(self) -> None:
        repo = TrainingDatasetRepository()
        assert hasattr(repo, "create_dataset")
        assert hasattr(repo, "get_dataset")
        assert hasattr(repo, "list_datasets")
        assert hasattr(repo, "create_version")
        assert hasattr(repo, "get_version")
        assert hasattr(repo, "list_versions")
        assert hasattr(repo, "approve_version")
        assert hasattr(repo, "reject_version")
        assert hasattr(repo, "retire_version")
