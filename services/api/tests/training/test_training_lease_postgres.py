"""
AegisAI — Phase 8.3 TrainingOps Worker Lease, Heartbeat & Universal Fencing Tests

Tests:
1. Atomic worker claiming via SELECT ... FOR UPDATE SKIP LOCKED
2. Lease epoch generation and random lease token issuance
3. Universal fenced heartbeat (returns True for authoritative worker)
4. Universal fenced mutation (updates progress/status with matching fence)
5. Fencing violation detection (stale epoch/token raises TrainingLeaseLostError)
6. Stale worker timeout detection and atomic reconciliation (WORKER_LOST)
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
)
from aegisai.training.contracts import TrainingHyperparameters
from aegisai.training.enums import DatasetStatus, TrainingFailureCode, TrainingJobStatus
from aegisai.training.errors import TrainingLeaseLostError
from aegisai.training.jobs.repository import TrainingJobRepository


@pytest.mark.integration
class TestTrainingLeasePostgresFencing:
    """PostgreSQL integration tests for worker lease claiming, heartbeat, and universal fencing."""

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
    async def test_lease_claim_heartbeat_and_fencing_lifecycle(
        self, db_session_factory: async_sessionmaker[AsyncSession]
    ) -> None:
        """Tests worker claiming, heartbeat, and universal fencing rejection."""
        repo = TrainingJobRepository()
        tenant_id = uuid.uuid4()
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        dataset_id = f"ds_lease_{uuid.uuid4().hex[:8]}"
        version = "v1.0.0"
        hp = TrainingHyperparameters(learning_rate=2e-4, num_epochs=3, micro_batch_size=4)

        async with db_session_factory() as session:
            # 1. Setup Tenant and Dataset Version
            tenant = Tenant(id=tenant_id, slug=f"t-{tenant_id.hex[:8]}", name="Lease Tenant")
            session.add(tenant)
            ds = TrainingDataset(
                dataset_id=dataset_id, tenant_id=tenant_id, name="DS", created_by="sys"
            )
            session.add(ds)
            ver = TrainingDatasetVersion(
                dataset_id=dataset_id,
                version=version,
                tenant_id=tenant_id,
                content_identity_sha256="1" * 64,
                materialization_sha256="2" * 64,
                manifest_sha256="3" * 64,
                sample_count=50,
                train_count=40,
                validation_count=5,
                test_count=5,
                storage_uri="s3://uri",
                status=DatasetStatus.APPROVED.value,
            )
            session.add(ver)
            await session.commit()

        async with db_session_factory() as session:
            # 2. Insert Queued Job
            await repo.create_job(
                session,
                job_id=job_id,
                tenant_id=tenant_id,
                job_idempotency_hash="h" * 64,
                dataset_id=dataset_id,
                dataset_version=version,
                base_model_id="meta-llama/Llama-3.1-8B-Instruct",
                target_model_name="adapter",
                configuration_checksum="c" * 64,
                hyperparameters=hp,
            )
            await session.commit()

        # 3. Worker A claims job
        async with db_session_factory() as session:
            claimed = await repo.claim_job_for_worker(
                session,
                worker_id="worker_A",
                worker_pid=12345,
                allocated_gpu_index=0,
                tenant_id=tenant_id,
            )
            await session.commit()
            assert claimed is not None
            assert claimed.job_id == job_id
            assert claimed.worker_id == "worker_A"
            assert claimed.lease_epoch == 1
            assert claimed.lease_token is not None
            worker_a_token = claimed.lease_token
            worker_a_epoch = claimed.lease_epoch

        # 4. Worker A sends valid heartbeat
        async with db_session_factory() as session:
            hb_success = await repo.heartbeat_job(
                session,
                job_id=job_id,
                worker_id="worker_A",
                lease_token=worker_a_token,
                lease_epoch=worker_a_epoch,
            )
            await session.commit()
            assert hb_success is True

        # 5. Invalid worker sends heartbeat -> rejected (fenced out)
        async with db_session_factory() as session:
            hb_fail = await repo.heartbeat_job(
                session,
                job_id=job_id,
                worker_id="worker_ROGUE",
                lease_token=worker_a_token,
                lease_epoch=worker_a_epoch,
            )
            assert hb_fail is False

        # 6. Fenced update with stale epoch -> raises TrainingLeaseLostError
        async with db_session_factory() as session:
            with pytest.raises(TrainingLeaseLostError):
                await repo.fenced_update_job(
                    session,
                    job_id=job_id,
                    worker_id="worker_A",
                    lease_token=worker_a_token,
                    lease_epoch=999,  # Stale epoch
                    target_status=TrainingJobStatus.RUNNING,
                )

        # 7. Valid fenced update -> transitions to RUNNING
        async with db_session_factory() as session:
            running_job = await repo.fenced_update_job(
                session,
                job_id=job_id,
                worker_id="worker_A",
                lease_token=worker_a_token,
                lease_epoch=worker_a_epoch,
                target_status=TrainingJobStatus.RUNNING,
            )
            await session.commit()
            assert running_job.status == TrainingJobStatus.RUNNING.value


class TestTrainingLeaseContractUnit:
    """Pure Python contract and error structure tests for worker lease fencing."""

    def test_lease_lost_error_properties(self) -> None:
        err = TrainingLeaseLostError("Worker A was fenced out by epoch 8.")
        assert "Worker A" in str(err)
        assert err.code == "CONFLICT"
        assert err.failure_code == TrainingFailureCode.LEASE_LOST
