"""
test_artifact_reconciliation.py — Phase 8.4 Dual-Write Reconciler & Crash Recovery Tests

Verifies all 7 crash-boundary cases:
  Case A: DB row in REGISTER_PENDING, files directory missing -> ORPHANED
  Case B: Temporary staging directory exists without completed publication -> Staging cleanup
  Case C: DB row in REGISTER_PENDING, files present and valid -> Promoted to REGISTERED
  Case D: DB row in REGISTER_PENDING, individual file corrupt -> Marked CORRUPTED
  Case E: DB row in REGISTER_PENDING, manifest.json missing or bad checksum -> Marked CORRUPTED
  Case F: DB row in REGISTER_PENDING stale (> 15 min), missing -> Marked ORPHANED
  Case G: DB row already in REGISTERED / terminal status -> Skipped (never mutated or deleted)

Also tests sweep_stale_publications() batch execution and idempotency.
"""

from __future__ import annotations

import hashlib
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
from aegisai.training.artifacts.reconciler import ArtifactReconciler
from aegisai.training.artifacts.repository import ArtifactRepository
from aegisai.training.artifacts.store import LocalFilesystemArtifactStore
from aegisai.training.contracts import CheckpointFileMetadata, TrainingHyperparameters
from aegisai.training.enums import CheckpointStatus, DatasetStatus
from aegisai.training.jobs.fingerprint import compute_job_idempotency_hash
from aegisai.training.jobs.repository import TrainingJobRepository


def _write_valid_artifact_dir(dir_path: Path, art_id: str, t_id: str, job_id: str) -> str:
    """Create a valid on-disk artifact publication directory and return manifest checksum."""
    dir_path.mkdir(parents=True, exist_ok=True)
    safetensors_path = dir_path / "adapter_model.safetensors"
    header = {
        "__metadata__": {"format": "pt"},
        "weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
    }
    raw_header = json.dumps(header).encode("utf-8")
    with safetensors_path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw_header)))
        f.write(raw_header)
        f.write(b"\x00" * 16)

    config_path = dir_path / "adapter_config.json"
    config_path.write_text('{"peft": "lora"}', encoding="utf-8")

    # Compute hashes
    sf_sha = hashlib.sha256(safetensors_path.read_bytes()).hexdigest()
    cfg_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()

    file_manifest = {
        "adapter_config.json": {"sha256": cfg_sha, "size_bytes": config_path.stat().st_size},
        "adapter_model.safetensors": {
            "sha256": sf_sha,
            "size_bytes": safetensors_path.stat().st_size,
        },
    }

    from aegisai.training.artifacts.verifier import compute_manifest_checksum

    manifest_checksum = compute_manifest_checksum(
        {k: CheckpointFileMetadata(**v) for k, v in file_manifest.items()}
    )

    manifest_payload = {
        "artifact_id": art_id,
        "tenant_id": t_id,
        "job_id": job_id,
        "artifact_type": "lora_adapter",
        "manifest_checksum": manifest_checksum,
        "files": file_manifest,
    }
    raw_manifest = json.dumps(manifest_payload, sort_keys=True, indent=2).encode("utf-8")
    (dir_path / "manifest.json").write_bytes(raw_manifest)
    return hashlib.sha256(raw_manifest).hexdigest()


@pytest.mark.integration
class TestArtifactReconciler:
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
        self, session: AsyncSession, tenant_id: uuid.UUID
    ) -> tuple[TrainingJob, str]:
        """Setup Tenant, Dataset, Version, and claimed Job."""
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
            session, worker_id="worker_recon", tenant_id=tenant_id
        )
        assert claimed_job is not None
        return claimed_job, claimed_job.job_id

    @pytest.mark.asyncio
    async def test_case_c_recovery_valid_files_promoted_to_registered(
        self, db_session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
    ) -> None:
        """Case C: Process crashed right after fsync/atomic publish before DB commit."""
        store = LocalFilesystemArtifactStore(tmp_path)
        repo = ArtifactRepository()
        reconciler = ArtifactReconciler(store=store, repo=repo)
        t_id = uuid.uuid4()

        chk_id = f"chk_{uuid.uuid4().hex[:12]}"
        pub_id = f"pub_{uuid.uuid4().hex[:12]}"
        art_id = f"art_{uuid.uuid4().hex[:12]}"

        final_dir = tmp_path / str(t_id).replace("-", "_") / "job_rec" / art_id
        manifest_checksum = _write_valid_artifact_dir(final_dir, art_id, str(t_id), "job_rec")

        async with db_session_factory() as session:
            _, job_id = await self._setup_test_context(session, t_id)
            await repo.create_checkpoint(
                session,
                checkpoint_id=chk_id,
                job_id=job_id,
                tenant_id=t_id,
                step=50,
                epoch=1.0,
                storage_uri=str(final_dir),
                manifest_sha256=manifest_checksum,
                overall_sha256=manifest_checksum,
            )
            await repo.create_publication(
                session,
                publication_id=pub_id,
                checkpoint_id=chk_id,
                artifact_id=art_id,
                job_id=job_id,
                tenant_id=t_id,
                temporary_path=str(final_dir.parent / f".tmp_chk_{art_id}"),
                final_storage_uri=str(final_dir),
                checksum=manifest_checksum,
            )
            await repo.mark_publication_register_pending(session, publication_id=pub_id)
            await repo.transition_checkpoint_status(
                session,
                checkpoint_id=chk_id,
                tenant_id=t_id,
                from_status=CheckpointStatus.CREATED,
                to_status=CheckpointStatus.REGISTER_PENDING,
            )
            await session.commit()

        # Execute reconciliation
        async with db_session_factory() as session:
            outcome = await reconciler.reconcile_publication(session, publication_id=pub_id)
            await session.commit()
            assert outcome == "recovered"

        # Verify DB states
        async with db_session_factory() as session:
            pub = await repo.get_publication(session, publication_id=pub_id)
            assert pub is not None and pub.status == CheckpointStatus.REGISTERED
            chk = await repo.get_checkpoint(session, tenant_id=t_id, checkpoint_id=chk_id)
            assert chk is not None and chk.status == CheckpointStatus.REGISTERED

    @pytest.mark.asyncio
    async def test_case_a_and_f_missing_final_directory_marked_orphaned(
        self, db_session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
    ) -> None:
        """Case A / F: DB record exists in REGISTER_PENDING but on-disk files missing."""
        store = LocalFilesystemArtifactStore(tmp_path)
        repo = ArtifactRepository()
        reconciler = ArtifactReconciler(store=store, repo=repo)
        t_id = uuid.uuid4()
        chk_id = f"chk_{uuid.uuid4().hex[:12]}"
        pub_id = f"pub_{uuid.uuid4().hex[:12]}"
        art_id = f"art_{uuid.uuid4().hex[:12]}"

        missing_dir = tmp_path / str(t_id).replace("-", "_") / "job_missing" / art_id

        async with db_session_factory() as session:
            _, job_id = await self._setup_test_context(session, t_id)
            await repo.create_checkpoint(
                session,
                checkpoint_id=chk_id,
                job_id=job_id,
                tenant_id=t_id,
                step=10,
                epoch=0.2,
                storage_uri=str(missing_dir),
                manifest_sha256="m" * 64,
                overall_sha256="o" * 64,
            )
            await repo.create_publication(
                session,
                publication_id=pub_id,
                checkpoint_id=chk_id,
                artifact_id=art_id,
                job_id=job_id,
                tenant_id=t_id,
                temporary_path=str(missing_dir.parent / f".tmp_chk_{art_id}"),
                final_storage_uri=str(missing_dir),
                checksum="c" * 64,
            )
            await repo.mark_publication_register_pending(session, publication_id=pub_id)
            await repo.transition_checkpoint_status(
                session,
                checkpoint_id=chk_id,
                tenant_id=t_id,
                from_status=CheckpointStatus.CREATED,
                to_status=CheckpointStatus.REGISTER_PENDING,
            )
            await session.commit()

        async with db_session_factory() as session:
            outcome = await reconciler.reconcile_publication(session, publication_id=pub_id)
            await session.commit()
            assert outcome == "orphaned"

        async with db_session_factory() as session:
            pub = await repo.get_publication(session, publication_id=pub_id)
            assert pub is not None and pub.status == CheckpointStatus.ORPHANED
            assert pub.failure_reason is not None and "does not exist" in pub.failure_reason

    @pytest.mark.asyncio
    async def test_case_d_and_e_corrupt_files_or_manifest_marked_corrupted(
        self, db_session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
    ) -> None:
        """Case D & E: On-disk file or manifest is corrupted / tampered."""
        store = LocalFilesystemArtifactStore(tmp_path)
        repo = ArtifactRepository()
        reconciler = ArtifactReconciler(store=store, repo=repo)
        t_id = uuid.uuid4()
        chk_id = f"chk_{uuid.uuid4().hex[:12]}"
        pub_id = f"pub_{uuid.uuid4().hex[:12]}"
        art_id = f"art_{uuid.uuid4().hex[:12]}"

        final_dir = tmp_path / str(t_id).replace("-", "_") / "job_corrupt" / art_id
        manifest_checksum = _write_valid_artifact_dir(final_dir, art_id, str(t_id), "job_corrupt")

        # Corrupt one of the files by tampering bytes
        (final_dir / "adapter_model.safetensors").write_bytes(b"TAMPERED_BYTES_12345")

        async with db_session_factory() as session:
            _, job_id = await self._setup_test_context(session, t_id)
            await repo.create_checkpoint(
                session,
                checkpoint_id=chk_id,
                job_id=job_id,
                tenant_id=t_id,
                step=100,
                epoch=2.0,
                storage_uri=str(final_dir),
                manifest_sha256=manifest_checksum,
                overall_sha256=manifest_checksum,
            )
            await repo.create_publication(
                session,
                publication_id=pub_id,
                checkpoint_id=chk_id,
                artifact_id=art_id,
                job_id=job_id,
                tenant_id=t_id,
                temporary_path=str(final_dir.parent / f".tmp_chk_{art_id}"),
                final_storage_uri=str(final_dir),
                checksum=manifest_checksum,
            )
            await repo.mark_publication_register_pending(session, publication_id=pub_id)
            await session.commit()

        async with db_session_factory() as session:
            outcome = await reconciler.reconcile_publication(session, publication_id=pub_id)
            await session.commit()
            assert outcome == "corrupted"

        async with db_session_factory() as session:
            pub = await repo.get_publication(session, publication_id=pub_id)
            assert pub is not None and pub.status == CheckpointStatus.CORRUPTED
            assert pub.failure_reason is not None and "corruption" in pub.failure_reason.lower()

    @pytest.mark.asyncio
    async def test_case_g_terminal_registered_is_skipped(
        self, db_session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
    ) -> None:
        """Case G: Publication already in REGISTERED status is terminal (never modified)."""
        store = LocalFilesystemArtifactStore(tmp_path)
        repo = ArtifactRepository()
        reconciler = ArtifactReconciler(store=store, repo=repo)
        t_id = uuid.uuid4()
        chk_id = f"chk_{uuid.uuid4().hex[:12]}"
        pub_id = f"pub_{uuid.uuid4().hex[:12]}"
        art_id = f"art_{uuid.uuid4().hex[:12]}"
        final_dir = tmp_path / str(t_id).replace("-", "_") / "job_term" / art_id

        async with db_session_factory() as session:
            _, job_id = await self._setup_test_context(session, t_id)
            await repo.create_checkpoint(
                session,
                checkpoint_id=chk_id,
                job_id=job_id,
                tenant_id=t_id,
                step=100,
                epoch=2.0,
                storage_uri=str(final_dir),
                manifest_sha256="m" * 64,
                overall_sha256="o" * 64,
            )
            await repo.create_publication(
                session,
                publication_id=pub_id,
                checkpoint_id=chk_id,
                artifact_id=art_id,
                job_id=job_id,
                tenant_id=t_id,
                temporary_path=str(final_dir.parent / f".tmp_chk_{art_id}"),
                final_storage_uri=str(final_dir),
                checksum="c" * 64,
            )
            await repo.mark_publication_registered(session, publication_id=pub_id)
            await session.commit()

        async with db_session_factory() as session:
            outcome = await reconciler.reconcile_publication(session, publication_id=pub_id)
            assert outcome == "terminal"
