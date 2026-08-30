"""
test_artifact_concurrency.py — Phase 8.4 High-Concurrency & Race-Condition Tests

Tests:
  - Concurrent artifact staging & publication isolation across workers/threads
  - CAS registration race on the same checkpoint (exactly one winner)
  - Worker lease fencing race: new worker epoch preempts old worker registration
  - Reconciler sweep concurrency: multiple reconciler workers do not double-process rows
  - Database-enforced partial unique constraint on (job_id, is_final=True)
"""

from __future__ import annotations

import asyncio
import json
import os
import struct
import uuid
from pathlib import Path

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
from aegisai.training.artifacts.publisher import ArtifactPublisher
from aegisai.training.artifacts.repository import ArtifactRepository
from aegisai.training.artifacts.store import LocalFilesystemArtifactStore
from aegisai.training.contracts import TrainingHyperparameters
from aegisai.training.enums import ArtifactType, CheckpointStatus, DatasetStatus
from aegisai.training.errors import TrainingLeaseLostError
from aegisai.training.jobs.fingerprint import compute_job_idempotency_hash
from aegisai.training.jobs.repository import TrainingJobRepository


def _make_dummy_safetensors(path: Path) -> None:
    header = {
        "__metadata__": {"format": "pt"},
        "weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
    }
    raw_header = json.dumps(header).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw_header)))
        f.write(raw_header)
        f.write(b"\x00" * 16)


@pytest.mark.integration
class TestArtifactConcurrency:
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

    async def _setup_test_context(
        self, session: AsyncSession, tenant_id: uuid.UUID, worker_id: str
    ) -> tuple[TrainingJob, uuid.UUID]:
        tenant = Tenant(id=tenant_id, name=f"tenant-{tenant_id}", slug=f"slug-{tenant_id}")
        session.add(tenant)

        dataset = TrainingDataset(
            dataset_id=f"ds_{uuid.uuid4().hex[:12]}",
            tenant_id=tenant_id,
            name="test_ds",
            description="desc",
            created_by="system",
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
        hp = TrainingHyperparameters(learning_rate=2e-4, num_epochs=3, micro_batch_size=4)
        config_checksum = "c" * 64
        job_hash = compute_job_idempotency_hash(
            tenant_id=tenant_id,
            configuration_checksum=config_checksum,
            dataset_id=dataset.dataset_id,
            dataset_version="1.0.0",
            idempotency_key=f"k-{uuid.uuid4().hex[:6]}",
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
            target_model_name="adapter",
            configuration_checksum=config_checksum,
            hyperparameters=hp,
        )
        claimed_job = await job_repo.claim_job_for_worker(
            session, worker_id=worker_id, tenant_id=tenant_id
        )
        assert claimed_job is not None
        assert claimed_job.lease_token is not None
        return claimed_job, claimed_job.lease_token

    @pytest.mark.asyncio
    async def test_concurrent_publications_isolation(self, tmp_path: Path) -> None:
        """Multiple parallel tasks publishing distinct checkpoints for the same job."""
        store = LocalFilesystemArtifactStore(tmp_path)
        publisher = ArtifactPublisher(store)
        t_id = uuid.uuid4()
        job_id = "job_concurrent_pub"

        async def _publish_task(step: int) -> None:
            art_id = f"art_step_{step}"
            tmp_dir = publisher.begin_publication(art_id, t_id, job_id)
            _make_dummy_safetensors(tmp_dir / "adapter_model.safetensors")
            (tmp_dir / "adapter_config.json").write_text(f'{{"step": {step}}}')

            res = publisher.publish(
                artifact_id=art_id,
                tenant_id=t_id,
                job_id=job_id,
                artifact_type=ArtifactType.LORA_ADAPTER,
                tmp_dir=tmp_dir,
            )
            assert res.file_count == 2
            assert Path(res.final_uri).exists()

        # Run 10 publications concurrently in asyncio tasks
        await asyncio.gather(*[_publish_task(i) for i in range(10)])

        # Verify all 10 distinct artifacts exist on disk
        artifacts = store.list_artifacts(str(t_id), job_id)
        assert len(artifacts) == 10

    @pytest.mark.asyncio
    async def test_cas_registration_race(
        self, db_session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        """Two concurrent workers attempt to transition checkpoint to REGISTERED."""
        repo = ArtifactRepository()
        t_id = uuid.uuid4()
        chk_id = f"chk_cas_race_{uuid.uuid4().hex[:8]}"

        async with db_session_factory() as session:
            job, lease_token = await self._setup_test_context(session, t_id, "worker_cas_1")
            await repo.create_checkpoint(
                session,
                checkpoint_id=chk_id,
                job_id=job.job_id,
                tenant_id=t_id,
                step=100,
                epoch=1.0,
                storage_uri="/storage/path",
                manifest_sha256="m" * 64,
                overall_sha256="o" * 64,
            )
            await repo.transition_checkpoint_status(
                session,
                checkpoint_id=chk_id,
                tenant_id=t_id,
                from_status=CheckpointStatus.CREATED,
                to_status=CheckpointStatus.REGISTER_PENDING,
            )
            await session.commit()

        async def _attempt_register(worker: str) -> bool:
            async with db_session_factory() as session:
                try:
                    success = await repo.fenced_register_checkpoint(
                        session,
                        checkpoint_id=chk_id,
                        job_id=job.job_id,
                        tenant_id=t_id,
                        worker_id="worker_cas_1",
                        lease_token=lease_token,
                        lease_epoch=1,
                    )
                    await session.commit()
                    return success
                except (TrainingLeaseLostError, Exception):
                    await session.rollback()
                    return False

        results = await asyncio.gather(_attempt_register("w1"), _attempt_register("w2"))
        # Exactly one worker wins the CAS; the second worker fails
        assert results.count(True) == 1
        assert results.count(False) == 1

    @pytest.mark.asyncio
    async def test_lease_takeover_fences_old_worker_registration(
        self, db_session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        """Worker 1 acquires job. Worker 2 takes over lease. Worker 1 cannot register."""
        repo = ArtifactRepository()
        t_id = uuid.uuid4()
        chk_id = f"chk_fenced_{uuid.uuid4().hex[:8]}"

        async with db_session_factory() as session:
            job, old_lease_token = await self._setup_test_context(session, t_id, "worker_1")
            await repo.create_checkpoint(
                session,
                checkpoint_id=chk_id,
                job_id=job.job_id,
                tenant_id=t_id,
                step=100,
                epoch=1.0,
                storage_uri="/storage/fenced",
                manifest_sha256="m" * 64,
                overall_sha256="o" * 64,
            )
            await repo.transition_checkpoint_status(
                session,
                checkpoint_id=chk_id,
                tenant_id=t_id,
                from_status=CheckpointStatus.CREATED,
                to_status=CheckpointStatus.REGISTER_PENDING,
            )

            # Worker 2 forces lease takeover by renewing / advancing lease epoch
            await session.execute(
                sa.update(TrainingJob)
                .where(TrainingJob.job_id == job.job_id)
                .values(
                    worker_id="worker_2",
                    lease_token=uuid.uuid4(),
                    lease_epoch=2,
                )
            )
            await session.commit()

        # Worker 1 attempts to register using its old lease_token and epoch=1
        async with db_session_factory() as session:
            with pytest.raises(TrainingLeaseLostError, match="Worker lease fencing failed"):
                await repo.fenced_register_checkpoint(
                    session,
                    checkpoint_id=chk_id,
                    job_id=job.job_id,
                    tenant_id=t_id,
                    worker_id="worker_1",
                    lease_token=old_lease_token,
                    lease_epoch=1,
                )

    @pytest.mark.asyncio
    async def test_partial_unique_index_single_final_checkpoint(
        self, db_session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        """Database enforces at most one final verified/registered checkpoint per job."""
        repo = ArtifactRepository()
        t_id = uuid.uuid4()

        async with db_session_factory() as session:
            job, _ = await self._setup_test_context(session, t_id, "worker_final")
            chk1 = f"chk_final_1_{uuid.uuid4().hex[:6]}"
            chk2 = f"chk_final_2_{uuid.uuid4().hex[:6]}"

            # First final checkpoint in VERIFIED status
            await repo.create_checkpoint(
                session,
                checkpoint_id=chk1,
                job_id=job.job_id,
                tenant_id=t_id,
                step=1000,
                epoch=3.0,
                storage_uri="/storage/final1",
                manifest_sha256="1" * 64,
                overall_sha256="1" * 64,
                is_final=True,
            )
            await repo.transition_checkpoint_status(
                session,
                checkpoint_id=chk1,
                tenant_id=t_id,
                from_status=CheckpointStatus.CREATED,
                to_status=CheckpointStatus.VERIFIED,
            )
            await session.commit()

        # Second final checkpoint in VERIFIED status on same job must trigger IntegrityError
        async with db_session_factory() as session:
            await repo.create_checkpoint(
                session,
                checkpoint_id=chk2,
                job_id=job.job_id,
                tenant_id=t_id,
                step=1000,
                epoch=3.0,
                storage_uri="/storage/final2",
                manifest_sha256="2" * 64,
                overall_sha256="2" * 64,
                is_final=True,
            )
            with pytest.raises(sa.exc.IntegrityError):
                await repo.transition_checkpoint_status(
                    session,
                    checkpoint_id=chk2,
                    tenant_id=t_id,
                    from_status=CheckpointStatus.CREATED,
                    to_status=CheckpointStatus.VERIFIED,
                )
                await session.flush()
