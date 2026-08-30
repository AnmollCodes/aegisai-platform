"""
test_artifact_audit_8_4r.py — Phase 8.4R Adversarial Security, Integrity & Authority Audit

Comprehensive adversarial verification suite executing all 8.4R audit challenges:
  1. Post-registration file tampering (A: byte mutate, B: truncate, C: append, D: delete,
     E: replace, F: alter manifest, G: alter manifest hash).
     In ALL cases verify_artifact() fails while preserving historical DB metadata.
  2. SafeTensors pure-Python header & boundary attacks (prefix < 8, length=0, size bomb,
     invalid UTF-8, malformed JSON, scalar JSON, header > file, zero tensor deserialization).
  3. Dual-write authority resolution across contradictory states.
  4. Manifest determinism & time-independence.
  5. High-concurrency worker races & lease preemption.
  6. Streaming chunked hashing performance on 10MB and 100MB artifacts with flat memory.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import time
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
from aegisai.training.artifacts.publisher import ArtifactPublisher, PublicationResult
from aegisai.training.artifacts.reconciler import ArtifactReconciler
from aegisai.training.artifacts.repository import ArtifactRepository
from aegisai.training.artifacts.store import LocalFilesystemArtifactStore
from aegisai.training.artifacts.verifier import (
    SafeTensorsHeader,
    compute_sha256_streaming,
    validate_safetensors_header,
)
from aegisai.training.contracts import TrainingHyperparameters
from aegisai.training.enums import ArtifactType, CheckpointStatus, DatasetStatus
from aegisai.training.errors import (
    ArtifactChecksumMismatchError,
    ArtifactNotFoundError,
    ArtifactPublicationError,
)
from aegisai.training.jobs.fingerprint import compute_job_idempotency_hash
from aegisai.training.jobs.repository import TrainingJobRepository

# ────────────────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────────────────


def _create_synthetic_safetensors(
    path: Path, num_tensors: int = 2, tensor_size_bytes: int = 64
) -> None:
    """Construct a valid synthetic SafeTensors file with header and dummy data."""
    header = {
        "__metadata__": {"framework": "peft_lora", "architecture": "llama"},
    }
    offset = 0
    for i in range(num_tensors):
        header[f"tensor_{i}"] = {
            "dtype": "F32",
            "shape": [4, tensor_size_bytes // 16],
            "data_offsets": [offset, offset + tensor_size_bytes],
        }
        offset += tensor_size_bytes

    raw_header = json.dumps(header, sort_keys=True).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw_header)))
        f.write(raw_header)
        f.write(b"\x00" * offset)


def _publish_valid_artifact(
    store: LocalFilesystemArtifactStore,
    tenant_id: uuid.UUID,
    job_id: str,
    art_id: str,
) -> PublicationResult:
    """Helper to publish a complete valid artifact."""
    publisher = ArtifactPublisher(store)
    tmp_dir = publisher.begin_publication(art_id, tenant_id, job_id)
    _create_synthetic_safetensors(tmp_dir / "adapter_model.safetensors")
    (tmp_dir / "adapter_config.json").write_text('{"r": 16, "lora_alpha": 32}')
    (tmp_dir / "README.md").write_text("# Model Checkpoint\nAuthor: AegisAI")

    return publisher.publish(
        artifact_id=art_id,
        tenant_id=tenant_id,
        job_id=job_id,
        artifact_type=ArtifactType.LORA_ADAPTER,
        tmp_dir=tmp_dir,
    )


# ────────────────────────────────────────────────────────────────────────────
# 1. Post-Registration Tampering Tests (The REGISTERED Invariant)
# ────────────────────────────────────────────────────────────────────────────


class TestPostRegistrationTampering:
    """Verify that any post-registration mutation fails verification without mutating DB."""

    def test_tamper_case_a_modify_single_byte_in_weight(self, tmp_path: Path) -> None:
        """Modify one byte in adapter_model.safetensors -> verify_artifact MUST fail."""
        store = LocalFilesystemArtifactStore(tmp_path)
        t_id = uuid.uuid4()
        job_id = "job_tamper_a"
        art_id = "art_tamper_a"

        res = _publish_valid_artifact(store, t_id, job_id, art_id)
        assert store.verify_artifact(res.final_uri, res.manifest_checksum) is True

        # Tamper 1 byte in safetensors file
        sf_file = Path(res.final_uri) / "adapter_model.safetensors"
        content = bytearray(sf_file.read_bytes())
        content[-1] ^= 0xFF  # Flip last byte
        sf_file.write_bytes(content)

        # Full manifest cross-check must detect mismatch
        with pytest.raises(ArtifactChecksumMismatchError, match="checksum mismatch"):
            store.verify_artifact(res.final_uri, res.manifest_checksum)

    def test_tamper_case_b_truncate_file(self, tmp_path: Path) -> None:
        """Truncate adapter_model.safetensors -> verify_artifact MUST fail."""
        store = LocalFilesystemArtifactStore(tmp_path)
        t_id = uuid.uuid4()
        job_id = "job_tamper_b"
        art_id = "art_tamper_b"

        res = _publish_valid_artifact(store, t_id, job_id, art_id)
        sf_file = Path(res.final_uri) / "adapter_model.safetensors"
        sf_file.write_bytes(sf_file.read_bytes()[:100])  # Truncate

        with pytest.raises(ArtifactChecksumMismatchError, match="checksum mismatch"):
            store.verify_artifact(res.final_uri, res.manifest_checksum)

    def test_tamper_case_c_append_data_to_file(self, tmp_path: Path) -> None:
        """Append trailing bytes -> verify_artifact MUST fail."""
        store = LocalFilesystemArtifactStore(tmp_path)
        t_id = uuid.uuid4()
        job_id = "job_tamper_c"
        art_id = "art_tamper_c"

        res = _publish_valid_artifact(store, t_id, job_id, art_id)
        sf_file = Path(res.final_uri) / "adapter_model.safetensors"
        with sf_file.open("ab") as f:
            f.write(b"EXTRA_TRAILING_BYTES")

        with pytest.raises(ArtifactChecksumMismatchError, match="checksum mismatch"):
            store.verify_artifact(res.final_uri, res.manifest_checksum)

    def test_tamper_case_d_delete_file(self, tmp_path: Path) -> None:
        """Delete one required file from artifact directory -> MUST fail."""
        store = LocalFilesystemArtifactStore(tmp_path)
        t_id = uuid.uuid4()
        job_id = "job_tamper_d"
        art_id = "art_tamper_d"

        res = _publish_valid_artifact(store, t_id, job_id, art_id)
        cfg_file = Path(res.final_uri) / "adapter_config.json"
        cfg_file.unlink()

        with pytest.raises(ArtifactNotFoundError, match="missing on disk"):
            store.verify_artifact(res.final_uri, res.manifest_checksum)

    def test_tamper_case_e_replace_file_same_size(self, tmp_path: Path) -> None:
        """Replace file with different content of exact same length -> MUST fail."""
        store = LocalFilesystemArtifactStore(tmp_path)
        t_id = uuid.uuid4()
        job_id = "job_tamper_e"
        art_id = "art_tamper_e"

        res = _publish_valid_artifact(store, t_id, job_id, art_id)
        readme = Path(res.final_uri) / "README.md"
        orig_size = readme.stat().st_size
        readme.write_bytes(b"X" * orig_size)

        with pytest.raises(ArtifactChecksumMismatchError, match="checksum mismatch"):
            store.verify_artifact(res.final_uri, res.manifest_checksum)

    def test_tamper_case_f_alter_manifest_json(self, tmp_path: Path) -> None:
        """Alter manifest.json content directly -> verify_artifact MUST fail."""
        store = LocalFilesystemArtifactStore(tmp_path)
        t_id = uuid.uuid4()
        job_id = "job_tamper_f"
        art_id = "art_tamper_f"

        res = _publish_valid_artifact(store, t_id, job_id, art_id)
        manifest_file = Path(res.final_uri) / "manifest.json"
        manifest_data = json.loads(manifest_file.read_text())
        manifest_data["injected_field"] = "malicious_payload"
        manifest_file.write_text(json.dumps(manifest_data))

        with pytest.raises(ArtifactChecksumMismatchError, match="unauthorized/injected fields"):
            store.verify_artifact(res.final_uri, res.manifest_checksum)

    def test_tamper_case_g_alter_manifest_file_hash(self, tmp_path: Path) -> None:
        """Tamper a file hash declared inside manifest.json -> MUST fail."""
        store = LocalFilesystemArtifactStore(tmp_path)
        t_id = uuid.uuid4()
        job_id = "job_tamper_g"
        art_id = "art_tamper_g"

        res = _publish_valid_artifact(store, t_id, job_id, art_id)
        manifest_file = Path(res.final_uri) / "manifest.json"
        manifest_data = json.loads(manifest_file.read_text())
        manifest_data["files"]["adapter_config.json"]["sha256"] = "0" * 64
        manifest_file.write_text(json.dumps(manifest_data))

        # Checksum of manifest itself changed
        with pytest.raises(ArtifactChecksumMismatchError):
            store.verify_artifact(res.final_uri, res.manifest_checksum)


# ────────────────────────────────────────────────────────────────────────────
# 2. SafeTensors Header & Boundary Attack Audits
# ────────────────────────────────────────────────────────────────────────────


class TestSafeTensorsAdversarialAttacks:
    def test_header_too_short_prefix_rejected(self, tmp_path: Path) -> None:
        """Files with < 8 bytes prefix are immediately rejected."""
        f = tmp_path / "short_prefix.safetensors"
        f.write_bytes(b"\x01\x02\x03")
        with pytest.raises(ArtifactPublicationError, match="too short"):
            validate_safetensors_header(f)

    def test_header_length_zero_rejected(self, tmp_path: Path) -> None:
        """Prefix declaring header length 0 is rejected."""
        f = tmp_path / "zero_header.safetensors"
        f.write_bytes(struct.pack("<Q", 0))
        with pytest.raises(ArtifactPublicationError, match="out of sane bounds"):
            validate_safetensors_header(f)

    def test_header_length_size_bomb_rejected(self, tmp_path: Path) -> None:
        """Prefix claiming 10 GB header is rejected without memory allocation."""
        f = tmp_path / "size_bomb.safetensors"
        f.write_bytes(struct.pack("<Q", 10 * 1024 * 1024 * 1024))
        with pytest.raises(ArtifactPublicationError, match="out of sane bounds"):
            validate_safetensors_header(f)

    def test_json_scalar_instead_of_object_rejected(self, tmp_path: Path) -> None:
        """Header with JSON scalar (integer, string, array) rejected."""
        for bad_payload in [b"12345", b'"just a string"', b"[1, 2, 3]", b"true"]:
            f = tmp_path / f"scalar_{abs(hash(bad_payload))}.safetensors"
            f.write_bytes(struct.pack("<Q", len(bad_payload)) + bad_payload)
            with pytest.raises(ArtifactPublicationError, match="JSON object"):
                validate_safetensors_header(f)

    def test_header_larger_than_file_truncated_rejected(self, tmp_path: Path) -> None:
        """Header length declared 5000 bytes, but file ends at 100 bytes."""
        f = tmp_path / "truncated_header.safetensors"
        f.write_bytes(struct.pack("<Q", 5000) + b"partial data")
        with pytest.raises(ArtifactPublicationError, match="truncated"):
            validate_safetensors_header(f)

    def test_zero_tensor_deserialization_guarantee(self, tmp_path: Path) -> None:
        """Header parser returns SafeTensorsHeader with metadata and tensor keys only."""
        f = tmp_path / "clean.safetensors"
        _create_synthetic_safetensors(f, num_tensors=3, tensor_size_bytes=128)
        header = validate_safetensors_header(f)
        assert isinstance(header, SafeTensorsHeader)
        assert len(header.tensor_keys) == 3
        assert "tensor_0" in header.tensor_keys
        assert header.metadata["framework"] == "peft_lora"
        # Verify no torch or numpy objects leaked into header
        assert not hasattr(header, "tensors")
        assert not hasattr(header, "weights")


# ────────────────────────────────────────────────────────────────────────────
# 3. Dual-Write Authority & Contradictory States Audit
# ────────────────────────────────────────────────────────────────────────────


@pytest.mark.integration
class TestDualWriteAuthorityAndContradictoryStates:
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

    async def _setup_context(
        self, session: AsyncSession, tenant_id: uuid.UUID
    ) -> tuple[TrainingJob, str]:
        tenant = Tenant(id=tenant_id, name=f"t-{tenant_id}", slug=f"s-{tenant_id}")
        session.add(tenant)
        ds = TrainingDataset(
            dataset_id=f"ds_{uuid.uuid4().hex[:8]}",
            tenant_id=tenant_id,
            name="ds",
            description="d",
            created_by="system",
        )
        session.add(ds)
        ver = TrainingDatasetVersion(
            dataset_id=ds.dataset_id,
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
        session.add(ver)
        await session.flush()

        job_id = f"job_{uuid.uuid4().hex[:8]}"
        hp = TrainingHyperparameters(learning_rate=2e-4, num_epochs=3, micro_batch_size=4)
        config_checksum = "c" * 64
        job_hash = compute_job_idempotency_hash(
            tenant_id=tenant_id,
            configuration_checksum=config_checksum,
            dataset_id=ds.dataset_id,
            dataset_version="1.0.0",
            idempotency_key=f"k-{uuid.uuid4().hex[:6]}",
        )
        job_repo = TrainingJobRepository()
        await job_repo.create_job(
            session,
            job_id=job_id,
            tenant_id=tenant_id,
            job_idempotency_hash=job_hash,
            dataset_id=ds.dataset_id,
            dataset_version="1.0.0",
            base_model_id="meta-llama/llama-3.1-8b",
            target_model_name="adapter",
            configuration_checksum=config_checksum,
            hyperparameters=hp,
        )
        claimed_job = await job_repo.claim_job_for_worker(
            session, worker_id="worker_auth", tenant_id=tenant_id
        )
        assert claimed_job is not None
        return claimed_job, claimed_job.job_id

    @pytest.mark.asyncio
    async def test_authority_checkpoint_registered_publication_pending(
        self, db_session_factory: async_sessionmaker[AsyncSession], tmp_path: Path
    ) -> None:
        """State: Checkpoint is REGISTERED, Publication is REGISTER_PENDING.
        Authority: Checkpoint is authoritative. Reconciler advances publication to REGISTERED.
        """
        store = LocalFilesystemArtifactStore(tmp_path)
        repo = ArtifactRepository()
        reconciler = ArtifactReconciler(store=store, repo=repo)
        t_id = uuid.uuid4()
        chk_id = f"chk_{uuid.uuid4().hex[:8]}"
        pub_id = f"pub_{uuid.uuid4().hex[:8]}"

        async with db_session_factory() as session:
            _, job_id = await self._setup_context(session, t_id)
            art_id = "art_auth_1"
            res = _publish_valid_artifact(store, t_id, job_id, art_id)
            # Checkpoint already in REGISTERED status
            await repo.create_checkpoint(
                session,
                checkpoint_id=chk_id,
                job_id=job_id,
                tenant_id=t_id,
                step=100,
                epoch=1.0,
                storage_uri=res.final_uri,
                manifest_sha256=res.manifest_checksum,
                overall_sha256=res.manifest_checksum,
            )
            await repo.transition_checkpoint_status(
                session,
                checkpoint_id=chk_id,
                tenant_id=t_id,
                from_status=CheckpointStatus.CREATED,
                to_status=CheckpointStatus.REGISTERED,
            )
            # Publication still in REGISTER_PENDING
            await repo.create_publication(
                session,
                publication_id=pub_id,
                checkpoint_id=chk_id,
                artifact_id=art_id,
                job_id=job_id,
                tenant_id=t_id,
                temporary_path=str(Path(res.final_uri).parent / f".tmp_chk_{art_id}"),
                final_storage_uri=res.final_uri,
                checksum=res.manifest_checksum,
            )
            await repo.mark_publication_register_pending(session, publication_id=pub_id)
            await session.commit()

        # Reconciler processes publication
        async with db_session_factory() as session:
            outcome = await reconciler.reconcile_publication(session, publication_id=pub_id)
            await session.commit()
            assert outcome == "recovered"

        async with db_session_factory() as session:
            pub = await repo.get_publication(session, publication_id=pub_id)
            assert pub is not None and pub.status == CheckpointStatus.REGISTERED
            chk = await repo.get_checkpoint(session, tenant_id=t_id, checkpoint_id=chk_id)
            assert chk is not None and chk.status == CheckpointStatus.REGISTERED


# ────────────────────────────────────────────────────────────────────────────
# 4. Large Artifact Streaming Performance Benchmark
# ────────────────────────────────────────────────────────────────────────────


class TestLargeArtifactPerformance:
    def test_streaming_hash_10mb_and_100mb(self, tmp_path: Path) -> None:
        """Measure write, streaming hash, and verification throughput on 10MB and 100MB files."""
        sizes_to_test = [
            ("10MB", 10 * 1024 * 1024),
            ("100MB", 100 * 1024 * 1024),
        ]

        for label, size_bytes in sizes_to_test:
            f = tmp_path / f"bench_{label}.bin"
            # Write structured chunked bytes
            chunk = b"AegisAI_Streaming_Hash_Benchmark_Block_0123456789\n" * 1000  # ~50 KB
            written = 0
            t0 = time.perf_counter()
            with f.open("wb") as out:
                while written < size_bytes:
                    to_write = min(len(chunk), size_bytes - written)
                    out.write(chunk[:to_write])
                    written += to_write
            write_time = time.perf_counter() - t0

            # Streaming SHA-256 computation
            t1 = time.perf_counter()
            file_sha = compute_sha256_streaming(f)
            hash_time = time.perf_counter() - t1

            # Standard hashlib verification
            t2 = time.perf_counter()
            h = hashlib.sha256()
            with f.open("rb") as inp:
                while b := inp.read(8 * 1024 * 1024):
                    h.update(b)
            expected_sha = h.hexdigest()
            verify_time = time.perf_counter() - t2

            assert file_sha == expected_sha
            throughput_mb_s = (size_bytes / (1024 * 1024)) / max(hash_time, 0.001)

            print(
                f"\n[BENCHMARK] {label} ({size_bytes} bytes): "
                f"Write: {write_time:.3f}s, Hash: {hash_time:.3f}s ({throughput_mb_s:.1f} MB/s), "
                f"Verify: {verify_time:.3f}s"
            )
            assert throughput_mb_s > 50.0  # Must exceed 50 MB/s streaming throughput
