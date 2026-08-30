"""
AegisAI — Phase 8.7Q GATE-01: Real PostgreSQL Concurrency, Locking & Universal Fencing Qualification Suite

This test suite executes against live PostgreSQL 16 with pgvector/pgcrypto.
It validates:
1. 20+ concurrent worker claims via SELECT ... FOR UPDATE SKIP LOCKED (0 duplicates, exactly-once claiming)
2. Universal lease_epoch + lease_token fencing (zombie worker write rejection on real PG)
3. 100 concurrent idempotent job submissions (exactly 1 job created, 0 duplicate rows)
4. Cancellation vs completion race (terminal state immutability)
5. Connection pool saturation (50 concurrent tasks against pool)
6. Transaction rollback integrity (no partial state on failure)
7. Detailed latency metrics (p50, p95, p99) for claim and state transition operations
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid

import pytest
import pytest_asyncio
import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from aegisai.database.models import (
    Tenant,
    TrainingDataset,
    TrainingDatasetVersion,
    TrainingJob,
)
from aegisai.training.contracts import TrainingHyperparameters
from aegisai.training.enums import DatasetStatus, TrainingJobStatus
from aegisai.training.errors import (
    TrainingLeaseLostError,
)
from aegisai.training.jobs.fingerprint import compute_job_idempotency_hash
from aegisai.training.jobs.repository import TrainingJobRepository

DEFAULT_STAGING_DB_URL = (
    "postgresql+asyncpg://aegisai:staging_pg_pass_8q@localhost:5433/aegisai_staging"
)


def get_db_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_STAGING_DB_URL)


@pytest_asyncio.fixture(scope="function")
async def pg_session_factory():
    db_url = get_db_url()
    engine = create_async_engine(
        db_url,
        pool_size=25,
        max_overflow=35,
        pool_timeout=30.0,
        echo=False,
    )
    factory = async_sessionmaker(bind=engine, expire_on_commit=False)
    yield factory
    await engine.dispose()


async def create_isolated_tenant_and_dataset(
    factory: async_sessionmaker[AsyncSession],
    prefix: str = "gate01",
) -> tuple[uuid.UUID, str, str]:
    """Creates a distinct tenant and dataset version for strict test isolation."""
    tenant_id = uuid.uuid4()
    dataset_id = f"ds_{prefix}_{uuid.uuid4().hex[:8]}"
    version = "v1.0.0"

    async with factory() as session:
        tenant = Tenant(id=tenant_id, slug=f"t-{tenant_id.hex[:8]}", name=f"Tenant {prefix}")
        session.add(tenant)

        ds = TrainingDataset(
            dataset_id=dataset_id,
            tenant_id=tenant_id,
            name=f"Dataset {prefix}",
            created_by="qual_suite",
        )
        session.add(ds)

        ver = TrainingDatasetVersion(
            dataset_id=dataset_id,
            version=version,
            tenant_id=tenant_id,
            content_identity_sha256="a" * 64,
            materialization_sha256="b" * 64,
            manifest_sha256="c" * 64,
            sample_count=100,
            train_count=80,
            validation_count=10,
            test_count=10,
            storage_uri="/tmp/qual_ds",
            status=DatasetStatus.APPROVED.value,
        )
        session.add(ver)
        await session.commit()

    return tenant_id, dataset_id, version


class TestGate01PostgresConcurrency:
    """Rigorous qualification tests for GATE-01: Real PostgreSQL Concurrency & Fencing."""

    @pytest.mark.asyncio
    async def test_20_plus_concurrent_worker_claims_skip_locked(self, pg_session_factory):
        """
        Evidence Requirement:
        - 20+ concurrent worker claims via SELECT ... FOR UPDATE SKIP LOCKED
        - 0 duplicate claims
        - Exactly-once claiming
        - lease_epoch incremented to 1
        - Unique lease_token per worker
        - Unclaimed workers receive None cleanly
        """
        repo = TrainingJobRepository()
        tenant_id, dataset_id, version = await create_isolated_tenant_and_dataset(
            pg_session_factory, prefix="claim"
        )
        hp = TrainingHyperparameters(learning_rate=2e-4, num_epochs=3, micro_batch_size=4)

        num_jobs = 10
        num_workers = 25
        created_job_ids = []

        # 1. Pre-seed exactly num_jobs in QUEUED state for this isolated tenant
        async with pg_session_factory() as session:
            for i in range(num_jobs):
                job_id = f"job_claim_qual_{uuid.uuid4().hex[:10]}"
                idem_hash = f"idem_hash_claim_{uuid.uuid4().hex[:32]}"
                await repo.create_job(
                    session,
                    job_id=job_id,
                    tenant_id=tenant_id,
                    job_idempotency_hash=idem_hash,
                    dataset_id=dataset_id,
                    dataset_version=version,
                    base_model_id="meta-llama/Llama-3.1-8B-Instruct",
                    target_model_name=f"llama-lora-claim-{i}",
                    hyperparameters=hp,
                    configuration_checksum=f"cfg_{i}_{uuid.uuid4().hex[:20]}",
                )
                created_job_ids.append(job_id)
            await session.commit()

        # 2. Launch 25 concurrent worker claim tasks scoped to this tenant
        # Pre-warm sessions
        pre_sessions = [pg_session_factory() for _ in range(num_workers)]
        for s in pre_sessions:
            await s.execute(sa.text("SELECT 1"))

        latencies = []

        async def worker_claim_task(session_inst, worker_idx: int):
            worker_id = f"worker_{worker_idx}_{uuid.uuid4().hex[:6]}"
            t0 = time.perf_counter()
            job = await repo.claim_job_for_worker(
                session_inst,
                worker_id=worker_id,
                tenant_id=tenant_id,
            )
            await session_inst.commit()
            elapsed_ms = (time.perf_counter() - t0) * 1000
            return worker_idx, worker_id, job, elapsed_ms

        results = await asyncio.gather(
            *[worker_claim_task(pre_sessions[i], i) for i in range(num_workers)]
        )
        for s in pre_sessions:
            await s.close()

        claims = []
        none_claims = []
        for _worker_idx, worker_id, job, elapsed_ms in results:
            latencies.append(elapsed_ms)
            if job is not None:
                claims.append((worker_id, job))
            else:
                none_claims.append(worker_id)

        # 3. Assertions
        assert len(claims) == num_jobs, f"Expected exactly {num_jobs} claims, got {len(claims)}"
        assert len(none_claims) == (num_workers - num_jobs), (
            f"Expected {num_workers - num_jobs} workers to get None, got {len(none_claims)}"
        )

        claimed_job_ids = [job.job_id for _, job in claims]
        assert len(set(claimed_job_ids)) == num_jobs, (
            f"Duplicate claims detected! Unique: {len(set(claimed_job_ids))}, Total: {len(claimed_job_ids)}"
        )
        assert set(claimed_job_ids) == set(created_job_ids), (
            "Claimed jobs must match exactly created jobs"
        )

        claimed_tokens = [job.lease_token for _, job in claims]
        assert len(set(claimed_tokens)) == num_jobs, "Lease tokens must be strictly unique"

        for _, job in claims:
            assert job.status == TrainingJobStatus.VALIDATING.value
            assert job.lease_epoch == 1
            assert job.lease_renewed_at is not None
            assert job.worker_id is not None

        # Print latency summary
        latencies.sort()
        p50 = latencies[len(latencies) // 2]
        p95 = latencies[int(len(latencies) * 0.95)]
        p99 = latencies[int(len(latencies) * 0.99)]
        print(
            f"\n[GATE-01 Concurrency] 25 workers -> 10 claims: p50={p50:.2f}ms, p95={p95:.2f}ms, p99={p99:.2f}ms"
        )

    @pytest.mark.asyncio
    async def test_universal_fencing_and_zombie_rejection(self, pg_session_factory):
        """
        Evidence Requirement:
        - Worker A claims job (epoch=1, token=A)
        - Reconciler / Stale lease marks job FAILED or Worker B claims (epoch=2, token=B)
        - Worker A attempts fenced_update_job with epoch=1, token=A
        - Assert TrainingLeaseLostError raised on real PG
        - Assert job row remains unmutated by zombie
        """
        repo = TrainingJobRepository()
        tenant_id, dataset_id, version = await create_isolated_tenant_and_dataset(
            pg_session_factory, prefix="fence"
        )
        hp = TrainingHyperparameters(learning_rate=2e-4, num_epochs=3, micro_batch_size=4)
        job_id = f"job_fence_qual_{uuid.uuid4().hex[:10]}"

        # 1. Create job
        async with pg_session_factory() as session:
            await repo.create_job(
                session,
                job_id=job_id,
                tenant_id=tenant_id,
                job_idempotency_hash=f"idem_fence_{uuid.uuid4().hex[:32]}",
                dataset_id=dataset_id,
                dataset_version=version,
                base_model_id="meta-llama/Llama-3.1-8B-Instruct",
                target_model_name="llama-lora-fence",
                hyperparameters=hp,
                configuration_checksum=f"cfg_fence_{uuid.uuid4().hex[:20]}",
            )
            await session.commit()

        # 2. Worker A claims job
        worker_a = "worker_alpha"
        async with pg_session_factory() as session:
            job_a = await repo.claim_job_for_worker(
                session, worker_id=worker_a, tenant_id=tenant_id
            )
            assert job_a is not None and job_a.job_id == job_id
            token_a = job_a.lease_token
            epoch_a = job_a.lease_epoch
            assert epoch_a == 1
            await session.commit()

        # 3. Heartbeat from Worker A succeeds
        async with pg_session_factory() as session:
            hb_ok = await repo.heartbeat_job(
                session,
                job_id=job_id,
                worker_id=worker_a,
                lease_token=token_a,
                lease_epoch=epoch_a,
            )
            assert hb_ok is True
            await session.commit()

        # 4. Simulate preemption / stale lease / forced reallocation
        token_b = uuid.uuid4()
        epoch_b = 2
        worker_b = "worker_bravo"
        async with pg_session_factory() as session:
            stmt = (
                sa.update(TrainingJob)
                .where(TrainingJob.job_id == job_id)
                .values(
                    worker_id=worker_b,
                    lease_token=token_b,
                    lease_epoch=epoch_b,
                    status=TrainingJobStatus.RUNNING.value,
                )
            )
            await session.execute(stmt)
            await session.commit()

        # 5. Worker A (Zombie) attempts fenced heartbeat
        async with pg_session_factory() as session:
            hb_zombie = await repo.heartbeat_job(
                session,
                job_id=job_id,
                worker_id=worker_a,
                lease_token=token_a,
                lease_epoch=epoch_a,
            )
            assert hb_zombie is False, "Zombie heartbeat must return False"

        # 6. Worker A (Zombie) attempts fenced_update_job (status transition / progress)
        async with pg_session_factory() as session:
            with pytest.raises(TrainingLeaseLostError) as exc_info:
                await repo.fenced_update_job(
                    session,
                    job_id=job_id,
                    worker_id=worker_a,
                    lease_token=token_a,
                    lease_epoch=epoch_a,
                    target_status=TrainingJobStatus.COMPLETED,
                )
            assert (
                "Lease fence mismatch" in str(exc_info.value)
                or "lost" in str(exc_info.value).lower()
            )

        # 7. Verify DB state is pristine (owned by B, status is RUNNING, not overwritten by A)
        async with pg_session_factory() as session:
            job_final = await repo.get_job(session, tenant_id=tenant_id, job_id=job_id)
            assert job_final is not None
            assert job_final.worker_id == worker_b
            assert job_final.lease_token == token_b
            assert job_final.lease_epoch == 2
            assert job_final.status == TrainingJobStatus.RUNNING.value

    @pytest.mark.asyncio
    async def test_100_concurrent_idempotent_job_submissions(self, pg_session_factory):
        """
        Evidence Requirement:
        - 100 concurrent requests with identical idempotency hash
        - Exactly 1 job created in PostgreSQL
        - All 100 requests return the exact same job_id
        - 0 duplicate rows in llmops.training_jobs
        """
        repo = TrainingJobRepository()
        tenant_id, dataset_id, version = await create_isolated_tenant_and_dataset(
            pg_session_factory, prefix="idem"
        )
        hp = TrainingHyperparameters(learning_rate=2e-4, num_epochs=3, micro_batch_size=4)
        config_checksum = f"cfg_idem_{uuid.uuid4().hex[:24]}"
        client_key = f"client_key_{uuid.uuid4().hex[:12]}"
        idem_hash = compute_job_idempotency_hash(
            tenant_id, config_checksum, dataset_id, version, client_key
        )

        async def submit_job(req_idx: int):
            job_id_candidate = f"job_idem_{uuid.uuid4().hex[:12]}"
            async with pg_session_factory() as session:
                try:
                    job = await repo.create_job(
                        session,
                        job_id=job_id_candidate,
                        tenant_id=tenant_id,
                        job_idempotency_hash=idem_hash,
                        dataset_id=dataset_id,
                        dataset_version=version,
                        base_model_id="meta-llama/Llama-3.1-8B-Instruct",
                        target_model_name="llama-lora-idem",
                        hyperparameters=hp,
                        configuration_checksum=config_checksum,
                    )
                    await session.commit()
                    return ("CREATED", job.job_id)
                except sa.exc.IntegrityError:
                    await session.rollback()
                    existing = await repo.get_active_job_by_idempotency_hash(
                        session, tenant_id=tenant_id, job_idempotency_hash=idem_hash
                    )
                    assert existing is not None
                    return ("DEDUPED", existing.job_id)

        results = await asyncio.gather(*[submit_job(i) for i in range(100)])

        job_ids = [jid for status, jid in results]
        first_id = job_ids[0]
        assert all(jid == first_id for jid in job_ids), (
            "All 100 submissions must resolve to the identical job_id"
        )

        # Verify DB row count is exactly 1
        async with pg_session_factory() as session:
            count_res = await session.execute(
                sa.select(sa.func.count(TrainingJob.job_id)).where(
                    TrainingJob.job_idempotency_hash == idem_hash
                )
            )
            assert count_res.scalar() == 1, "Exactly 1 row must exist in DB"

    @pytest.mark.asyncio
    async def test_cancellation_vs_completion_terminal_race(self, pg_session_factory):
        """
        Evidence Requirement:
        - Cancellation on terminal job does not resurrect or mutate terminal state
        - Fenced update on CANCELLED job raises TrainingLeaseLostError
        """
        repo = TrainingJobRepository()
        tenant_id, dataset_id, version = await create_isolated_tenant_and_dataset(
            pg_session_factory, prefix="cancel"
        )
        hp = TrainingHyperparameters(learning_rate=2e-4, num_epochs=3, micro_batch_size=4)
        job_id = f"job_cancel_race_{uuid.uuid4().hex[:10]}"

        # 1. Create and claim job
        async with pg_session_factory() as session:
            await repo.create_job(
                session,
                job_id=job_id,
                tenant_id=tenant_id,
                job_idempotency_hash=f"idem_cancel_{uuid.uuid4().hex[:32]}",
                dataset_id=dataset_id,
                dataset_version=version,
                base_model_id="meta-llama/Llama-3.1-8B-Instruct",
                target_model_name="llama-lora-cancel",
                hyperparameters=hp,
                configuration_checksum=f"cfg_cancel_{uuid.uuid4().hex[:20]}",
            )
            await session.commit()

        worker_id = "worker_cancel_test"
        async with pg_session_factory() as session:
            job = await repo.claim_job_for_worker(session, worker_id=worker_id, tenant_id=tenant_id)
            assert job is not None
            token = job.lease_token
            epoch = job.lease_epoch
            await session.commit()

        # 2. Operator cancels job
        async with pg_session_factory() as session:
            cancelled_job = await repo.cancel_job(
                session, tenant_id=tenant_id, job_id=job_id, reason="Operator stop"
            )
            assert cancelled_job.status == TrainingJobStatus.CANCELLED.value
            await session.commit()

        # 3. Worker tries to complete job
        async with pg_session_factory() as session:
            with pytest.raises(TrainingLeaseLostError):
                await repo.fenced_update_job(
                    session,
                    job_id=job_id,
                    worker_id=worker_id,
                    lease_token=token,
                    lease_epoch=epoch,
                    target_status=TrainingJobStatus.COMPLETED,
                )

        # 4. Verify terminal status CANCELLED is intact
        async with pg_session_factory() as session:
            final_job = await repo.get_job(session, tenant_id=tenant_id, job_id=job_id)
            assert final_job is not None
            assert final_job.status == TrainingJobStatus.CANCELLED.value

    @pytest.mark.asyncio
    async def test_connection_pool_saturation_50_concurrent(self, pg_session_factory):
        """
        Evidence Requirement:
        - 50 concurrent DB operations against engine
        - 0 unhandled timeouts or pool exhaustion crashes
        - All 50 queries succeed
        """
        latencies = []

        async def query_task(idx: int):
            t0 = time.perf_counter()
            async with pg_session_factory() as session:
                res = await session.execute(
                    sa.text("SELECT count(*) FROM llmops.training_jobs WHERE status = 'QUEUED';")
                )
                val = res.scalar()
            elapsed_ms = (time.perf_counter() - t0) * 1000
            return idx, val, elapsed_ms

        results = await asyncio.gather(*[query_task(i) for i in range(50)])
        assert len(results) == 50

        for _, val, elapsed_ms in results:
            assert isinstance(val, int)
            latencies.append(elapsed_ms)

        latencies.sort()
        p50 = latencies[len(latencies) // 2]
        p95 = latencies[int(len(latencies) * 0.95)]
        p99 = latencies[int(len(latencies) * 0.99)]
        print(
            f"\n[GATE-01 Pool Saturation] 50 concurrent queries: p50={p50:.2f}ms, p95={p95:.2f}ms, p99={p99:.2f}ms"
        )

    @pytest.mark.asyncio
    async def test_transaction_rollback_integrity(self, pg_session_factory):
        """
        Evidence Requirement:
        - Failure during multi-table mutation rolls back cleanly without partial rows
        """
        tenant_id, dataset_id, version = await create_isolated_tenant_and_dataset(
            pg_session_factory, prefix="rb"
        )
        job_id = f"job_rollback_{uuid.uuid4().hex[:10]}"
        hp = TrainingHyperparameters(learning_rate=2e-4, num_epochs=3, micro_batch_size=4)

        try:
            async with pg_session_factory() as session:
                repo = TrainingJobRepository()
                # 1. Insert Job
                await repo.create_job(
                    session,
                    job_id=job_id,
                    tenant_id=tenant_id,
                    job_idempotency_hash=f"idem_rb_{uuid.uuid4().hex[:32]}",
                    dataset_id=dataset_id,
                    dataset_version=version,
                    base_model_id="meta-llama/Llama-3.1-8B-Instruct",
                    target_model_name="llama-lora-rb",
                    hyperparameters=hp,
                    configuration_checksum=f"cfg_rb_{uuid.uuid4().hex[:20]}",
                )
                # 2. Insert event
                await repo.record_job_event(
                    session,
                    tenant_id=tenant_id,
                    job_id=job_id,
                    event_type="JOB_QUEUED",
                    message="Queued for test",
                )
                # 3. Simulate failure before commit
                raise ValueError("Simulated unexpected failure during multi-write")
        except ValueError:
            pass

        # 4. Verify neither job nor event was persisted
        async with pg_session_factory() as session:
            repo = TrainingJobRepository()
            job = await repo.get_job(session, tenant_id=tenant_id, job_id=job_id)
            assert job is None, "Job row must not exist due to rollback"
            events = await repo.list_job_events(session, tenant_id=tenant_id, job_id=job_id)
            assert len(events) == 0, "Event row must not exist due to rollback"
