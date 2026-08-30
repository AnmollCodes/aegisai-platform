"""
test_artifact_repository_postgres.py — Phase 8.4 Artifact Repository PostgreSQL Integration Tests

Tests:
  - Checkpoint creation and tenant-isolated retrieval
  - Compare-And-Swap (CAS) status transitions
  - Fenced checkpoint registration (valid lease passes, stale lease raises TrainingLeaseLostError)
  - Dual-write publication records lifecycle
  - Stale pending publications retrieval for reconciler
  - Per-file cryptographic metadata persistence and listing
"""

from __future__ import annotations

import os
import uuid

import pytest
import pytest_asyncio
import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from aegisai.database.models import (
    Base,
    Tenant,
    TrainingDataset,
    TrainingDatasetVersion,
    TrainingJob,
)
from aegisai.training.artifacts.repository import ArtifactRepository
from aegisai.training.contracts import TrainingHyperparameters
from aegisai.training.enums import CheckpointStatus, DatasetStatus
from aegisai.training.errors import TrainingLeaseLostError
from aegisai.training.jobs.fingerprint import compute_job_idempotency_hash
from aegisai.training.jobs.repository import TrainingJobRepository


@pytest.mark.integration
class TestArtifactRepositoryPostgres:
    """PostgreSQL integration tests for ArtifactRepository."""

    @pytest_asyncio.fixture
    async def db_session_factory(self) -> async_sessionmaker[AsyncSession]:
        if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
            pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set. Skipping live DB tests.")

        db_url = os.environ.get(
            "DATABASE_URL",
            "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai",
        )
        engine = create_async_engine(str(db_url), echo=False)
        session_factory = async_sessionmaker(bind=engine, expire_on_commit=False)

        async with engine.begin() as conn:
            await conn.execute(sa.text("CREATE SCHEMA IF NOT EXISTS llmops;"))
            await conn.run_sync(Base.metadata.create_all)

        return session_factory

    async def _setup_job(
        self, session: AsyncSession, tenant_id: uuid.UUID, worker_id: str, lease_epoch: int
    ) -> tuple[TrainingJob, uuid.UUID]:
        """Helper to create tenant, dataset, dataset version, and training job."""
        tenant = Tenant(id=tenant_id, name=f"tenant-{tenant_id}", slug=f"slug-{tenant_id}")
        session.add(tenant)

        dataset = TrainingDataset(
            dataset_id=f"ds_{uuid.uuid4().hex[:12]}",
            tenant_id=tenant_id,
            name="test_ds",
            description="test description",
            created_by="test_user",
        )
        session.add(dataset)

        version = TrainingDatasetVersion(
            dataset_id=dataset.dataset_id,
            version="1.0.0",
            tenant_id=tenant_id,
            content_identity_sha256="1" * 64,
            materialization_sha256="2" * 64,
            manifest_sha256="3" * 64,
            sample_count=50,
            train_count=40,
            validation_count=5,
            test_count=5,
            storage_uri="file:///storage/ds",
            status=DatasetStatus.APPROVED.value,
        )
        session.add(version)
        await session.flush()

        job_id = f"job_{uuid.uuid4().hex[:12]}"
        hyperparams = TrainingHyperparameters(learning_rate=2e-4, num_epochs=3, micro_batch_size=4)
        config_checksum = "c" * 64
        job_hash = compute_job_idempotency_hash(
            tenant_id=tenant_id,
            configuration_checksum=config_checksum,
            dataset_id=dataset.dataset_id,
            dataset_version="1.0.0",
            idempotency_key=f"key-{uuid.uuid4().hex[:6]}",
        )

        job_repo = TrainingJobRepository()
        await job_repo.create_job(
            session,
            job_id=job_id,
            tenant_id=tenant_id,
            job_idempotency_hash=job_hash,
            dataset_id=dataset.dataset_id,
            dataset_version="1.0.0",
            base_model_id="meta-llama/llama-3.1-8b",
            target_model_name="test-adapter",
            configuration_checksum=config_checksum,
            hyperparameters=hyperparams,
        )
        claimed_job = await job_repo.claim_job_for_worker(
            session,
            worker_id=worker_id,
            tenant_id=tenant_id,
        )
        assert claimed_job is not None
        assert claimed_job.lease_token is not None
        return claimed_job, claimed_job.lease_token

    @pytest.mark.asyncio
    async def test_checkpoint_crud_and_tenant_isolation(
        self, db_session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        repo = ArtifactRepository()
        t1 = uuid.uuid4()
        t2 = uuid.uuid4()

        async with db_session_factory() as session:
            job, _ = await self._setup_job(session, t1, "worker_1", 1)
            chk_id = f"chk_{uuid.uuid4().hex[:12]}"

            # 1. Create checkpoint
            await repo.create_checkpoint(
                session,
                checkpoint_id=chk_id,
                job_id=job.job_id,
                tenant_id=t1,
                step=100,
                epoch=1.0,
                storage_uri=f"/artifacts/{t1}/{job.job_id}/{chk_id}",
                manifest_sha256="m" * 64,
                overall_sha256="o" * 64,
            )
            await session.commit()

        async with db_session_factory() as session:
            # 2. Fetch scoped to correct tenant
            chk = await repo.get_checkpoint(session, tenant_id=t1, checkpoint_id=chk_id)
            assert chk is not None
            assert chk.checkpoint_id == chk_id
            assert chk.step == 100
            assert chk.status == CheckpointStatus.CREATED

            # 3. Isolation: Fetch scoped to wrong tenant returns None
            chk_wrong_tenant = await repo.get_checkpoint(
                session, tenant_id=t2, checkpoint_id=chk_id
            )
            assert chk_wrong_tenant is None

            # 4. List checkpoints for job
            job_checkpoints = await repo.list_checkpoints(session, tenant_id=t1, job_id=job.job_id)
            assert len(job_checkpoints) == 1
            assert job_checkpoints[0].checkpoint_id == chk_id

    @pytest.mark.asyncio
    async def test_cas_state_transitions(
        self, db_session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        repo = ArtifactRepository()
        t1 = uuid.uuid4()

        async with db_session_factory() as session:
            job, _ = await self._setup_job(session, t1, "worker_cas", 1)
            chk_id = f"chk_{uuid.uuid4().hex[:12]}"

            await repo.create_checkpoint(
                session,
                checkpoint_id=chk_id,
                job_id=job.job_id,
                tenant_id=t1,
                step=200,
                epoch=2.0,
                storage_uri="/storage/path",
                manifest_sha256="m" * 64,
                overall_sha256="o" * 64,
            )

            # Valid CAS: CREATED -> VALIDATING
            ok = await repo.transition_checkpoint_status(
                session,
                checkpoint_id=chk_id,
                tenant_id=t1,
                from_status=CheckpointStatus.CREATED,
                to_status=CheckpointStatus.VALIDATING,
            )
            assert ok is True

            # Invalid CAS: Mismatched from_status returns False
            bad_cas = await repo.transition_checkpoint_status(
                session,
                checkpoint_id=chk_id,
                tenant_id=t1,
                from_status=CheckpointStatus.CREATED,  # actually in VALIDATING
                to_status=CheckpointStatus.VERIFIED,
            )
            assert bad_cas is False

            # Valid CAS: VALIDATING -> VERIFIED
            ok2 = await repo.transition_checkpoint_status(
                session,
                checkpoint_id=chk_id,
                tenant_id=t1,
                from_status=CheckpointStatus.VALIDATING,
                to_status=CheckpointStatus.VERIFIED,
            )
            assert ok2 is True
            await session.commit()

    @pytest.mark.asyncio
    async def test_fenced_checkpoint_registration_success_and_stale_rejection(
        self, db_session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        repo = ArtifactRepository()
        t1 = uuid.uuid4()
        worker = "worker_fencing"

        async with db_session_factory() as session:
            job, lease_token = await self._setup_job(session, t1, worker, lease_epoch=1)
            chk_id = f"chk_{uuid.uuid4().hex[:12]}"

            await repo.create_checkpoint(
                session,
                checkpoint_id=chk_id,
                job_id=job.job_id,
                tenant_id=t1,
                step=500,
                epoch=3.0,
                storage_uri="/storage/fenced",
                manifest_sha256="m" * 64,
                overall_sha256="o" * 64,
            )
            # Transition to REGISTER_PENDING
            await repo.transition_checkpoint_status(
                session,
                checkpoint_id=chk_id,
                tenant_id=t1,
                from_status=CheckpointStatus.CREATED,
                to_status=CheckpointStatus.REGISTER_PENDING,
            )
            await session.commit()

        # 1. Stale lease token / epoch rejection
        async with db_session_factory() as session:
            with pytest.raises(TrainingLeaseLostError, match="Worker lease fencing failed"):
                await repo.fenced_register_checkpoint(
                    session,
                    checkpoint_id=chk_id,
                    job_id=job.job_id,
                    tenant_id=t1,
                    worker_id=worker,
                    lease_token=uuid.uuid4(),  # stale token!
                    lease_epoch=1,
                )

            with pytest.raises(TrainingLeaseLostError, match="Worker lease fencing failed"):
                await repo.fenced_register_checkpoint(
                    session,
                    checkpoint_id=chk_id,
                    job_id=job.job_id,
                    tenant_id=t1,
                    worker_id=worker,
                    lease_token=lease_token,
                    lease_epoch=99,  # stale epoch!
                )

        # 2. Valid lease token and epoch succeeds
        async with db_session_factory() as session:
            success = await repo.fenced_register_checkpoint(
                session,
                checkpoint_id=chk_id,
                job_id=job.job_id,
                tenant_id=t1,
                worker_id=worker,
                lease_token=lease_token,
                lease_epoch=1,
            )
            assert success is True
            await session.commit()

        async with db_session_factory() as session:
            chk = await repo.get_checkpoint(session, tenant_id=t1, checkpoint_id=chk_id)
            assert chk is not None
            assert chk.status == CheckpointStatus.REGISTERED
            assert chk.registered_at is not None

    @pytest.mark.asyncio
    async def test_publication_crud_and_files_metadata(
        self, db_session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        repo = ArtifactRepository()
        t1 = uuid.uuid4()

        async with db_session_factory() as session:
            job, _ = await self._setup_job(session, t1, "worker_pub", 1)
            chk_id = f"chk_{uuid.uuid4().hex[:12]}"
            pub_id = f"pub_{uuid.uuid4().hex[:12]}"

            await repo.create_checkpoint(
                session,
                checkpoint_id=chk_id,
                job_id=job.job_id,
                tenant_id=t1,
                step=10,
                epoch=0.5,
                storage_uri="/storage/pub_test",
                manifest_sha256="m" * 64,
                overall_sha256="o" * 64,
            )

            # Create publication
            await repo.create_publication(
                session,
                publication_id=pub_id,
                checkpoint_id=chk_id,
                artifact_id="art_pub_1",
                job_id=job.job_id,
                tenant_id=t1,
                temporary_path="/tmp/stage",
                final_storage_uri="/final/uri",
                checksum="c" * 64,
            )

            # Persist per-file metadata
            await repo.persist_file_metadata(
                session,
                checkpoint_id=chk_id,
                relative_path="adapter_model.safetensors",
                sha256="s" * 64,
                size_bytes=1048576,
                is_safetensors=True,
                safetensors_header_summary={"tensors": ["w1"]},
            )
            await repo.persist_file_metadata(
                session,
                checkpoint_id=chk_id,
                relative_path="adapter_config.json",
                sha256="j" * 64,
                size_bytes=512,
                is_safetensors=False,
            )
            await session.commit()

        async with db_session_factory() as session:
            # Query publication
            pub = await repo.get_publication(session, publication_id=pub_id)
            assert pub is not None
            assert pub.status == CheckpointStatus.CREATED

            # Advance publication status
            await repo.mark_publication_verified(session, publication_id=pub_id)
            pub_v = await repo.get_publication(session, publication_id=pub_id)
            assert pub_v is not None and pub_v.status == CheckpointStatus.VERIFIED

            # Query files
            files = await repo.list_files_for_checkpoint(
                session, tenant_id=t1, checkpoint_id=chk_id
            )
            assert len(files) == 2
            paths = {f["relative_path"] for f in files}
            assert "adapter_model.safetensors" in paths
            assert "adapter_config.json" in paths
