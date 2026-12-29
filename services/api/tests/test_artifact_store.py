"""
test_artifact_store.py — Phase 8.4 Artifact Store & Publisher Tests

Tests:
  - LocalFilesystemArtifactStore directory management and isolation
  - Two-phase staging (.tmp_chk_<id>) and cleanup of pre-existing stale tmp dirs
  - fsync finalization
  - Atomic rename (os.replace)
  - Immutability / Overwrite rejection for registered artifacts
  - Manifest verification and checksum comparison
  - Idempotent delete_publication
  - list_artifacts scoping
  - ArtifactPublisher 11-step protocol execution
  - Empty directory rejection
  - Crash / pre-publish corruption detection
"""

from __future__ import annotations

import json
import struct
import uuid
from pathlib import Path

import pytest

from aegisai.training.artifacts.publisher import ArtifactPublisher, PublicationResult
from aegisai.training.artifacts.store import LocalFilesystemArtifactStore
from aegisai.training.enums import ArtifactType
from aegisai.training.errors import (
    ArtifactChecksumMismatchError,
    ArtifactNotFoundError,
    ArtifactPublicationError,
)


def _make_dummy_safetensors(path: Path, meta: dict | None = None) -> None:
    """Create a minimal valid SafeTensors file."""
    header = {
        "__metadata__": meta or {"format": "pt"},
        "weight": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, 64]},
    }
    raw_header = json.dumps(header).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw_header)))
        f.write(raw_header)
        f.write(b"\x00" * 64)  # 64 bytes of dummy tensor data


# ────────────────────────────────────────────────────────────────────────────
# LocalFilesystemArtifactStore Tests
# ────────────────────────────────────────────────────────────────────────────


class TestLocalFilesystemArtifactStore:
    def test_init_creates_root(self, tmp_path: Path) -> None:
        root = tmp_path / "artifacts_root"
        store = LocalFilesystemArtifactStore(root)
        assert root.exists()
        assert store.root == root.resolve()

    def test_begin_publication_creates_staging_dir(self, tmp_path: Path) -> None:
        store = LocalFilesystemArtifactStore(tmp_path)
        t_id = str(uuid.uuid4())
        job_id = "job_12345"
        art_id = "art_001"

        tmp_dir = store.begin_publication(art_id, t_id, job_id)
        assert tmp_dir.exists()
        assert tmp_dir.is_dir()
        assert tmp_dir.name == f".tmp_chk_{art_id}"

    def test_begin_publication_cleans_stale_staging(self, tmp_path: Path) -> None:
        store = LocalFilesystemArtifactStore(tmp_path)
        t_id = str(uuid.uuid4())
        job_id = "job_stale"
        art_id = "art_stale"

        # Create first staging dir and write junk
        tmp_dir1 = store.begin_publication(art_id, t_id, job_id)
        stale_file = tmp_dir1 / "stale.tmp"
        stale_file.write_text("old crashed attempt")

        # Second begin_publication should purge previous staging dir
        tmp_dir2 = store.begin_publication(art_id, t_id, job_id)
        assert tmp_dir2.exists()
        assert not stale_file.exists()

    def test_finalize_files_fsync(self, tmp_path: Path) -> None:
        store = LocalFilesystemArtifactStore(tmp_path)
        tmp_dir = store.begin_publication("art_fsync", str(uuid.uuid4()), "job_fsync")
        dummy_file = tmp_dir / "weights.bin"  # raw file in tmp
        dummy_file.write_bytes(b"12345")
        # finalize_files must run cleanly without error
        store.finalize_files(tmp_dir)

    def test_publish_atomically_success(self, tmp_path: Path) -> None:
        store = LocalFilesystemArtifactStore(tmp_path)
        t_id = str(uuid.uuid4())
        job_id = "job_atomic"
        art_id = "art_atomic"

        tmp_dir = store.begin_publication(art_id, t_id, job_id)
        f = tmp_dir / "data.txt"
        f.write_text("published content")

        t_norm = t_id.lower().replace("-", "_")
        final_uri = str(tmp_path / t_norm / job_id / art_id)

        store.publish_atomically(tmp_dir, final_uri)
        assert not tmp_dir.exists()
        final_path = Path(final_uri)
        assert final_path.exists()
        assert (final_path / "data.txt").read_text() == "published content"

    def test_publish_atomically_overwrite_rejection(self, tmp_path: Path) -> None:
        store = LocalFilesystemArtifactStore(tmp_path)
        t_id = str(uuid.uuid4())
        job_id = "job_overwrite"
        art_id = "art_overwrite"

        tmp_dir = store.begin_publication(art_id, t_id, job_id)
        (tmp_dir / "v1.txt").write_text("v1")

        t_norm = t_id.lower().replace("-", "_")
        final_uri = str(tmp_path / t_norm / job_id / art_id)
        store.publish_atomically(tmp_dir, final_uri)

        # Attempt to publish another tmp_dir over existing final_uri
        tmp_dir2 = store.begin_publication("art_overwrite_2", t_id, job_id)
        (tmp_dir2 / "v2.txt").write_text("v2")

        with pytest.raises(ArtifactPublicationError, match="already exists"):
            store.publish_atomically(tmp_dir2, final_uri)

    def test_verify_artifact_success(self, tmp_path: Path) -> None:
        import hashlib
        import json
        import struct

        store = LocalFilesystemArtifactStore(tmp_path)
        art_dir = tmp_path / "tenant1" / "job1" / "art1"
        art_dir.mkdir(parents=True)
        # Smallest valid SafeTensors file: 8-byte header length, JSON header, one float32.
        header = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
        weights = struct.pack("<Q", len(header)) + header + b"\x00" * 4
        (art_dir / "weights.safetensors").write_bytes(weights)
        w_sha = hashlib.sha256(weights).hexdigest()

        from aegisai.training.artifacts.verifier import compute_manifest_checksum
        from aegisai.training.contracts import CheckpointFileMetadata

        file_meta = {
            "weights.safetensors": CheckpointFileMetadata(sha256=w_sha, size_bytes=len(weights))
        }
        checksum = compute_manifest_checksum(file_meta)

        manifest_data = {
            "artifact_id": "art1",
            "tenant_id": "tenant1",
            "job_id": "job1",
            "artifact_type": "LORA_ADAPTER",
            "manifest_checksum": checksum,
            "files": {"weights.safetensors": {"sha256": w_sha, "size_bytes": len(weights)}},
        }
        (art_dir / "manifest.json").write_text(json.dumps(manifest_data))

        assert store.verify_artifact(str(art_dir), checksum) is True

    def test_verify_artifact_missing_manifest_raises(self, tmp_path: Path) -> None:
        store = LocalFilesystemArtifactStore(tmp_path)
        art_dir = tmp_path / "tenant1" / "job1" / "art_no_manifest"
        art_dir.mkdir(parents=True)
        with pytest.raises(ArtifactNotFoundError, match="manifest.json not found"):
            store.verify_artifact(str(art_dir), "somechecksum")

    def test_verify_artifact_checksum_mismatch_raises(self, tmp_path: Path) -> None:
        import hashlib
        import json

        store = LocalFilesystemArtifactStore(tmp_path)
        art_dir = tmp_path / "tenant1" / "job1" / "art_bad_hash"
        art_dir.mkdir(parents=True)
        (art_dir / "weights.safetensors").write_bytes(b"\x00" * 32)
        w_sha = hashlib.sha256(b"\x00" * 32).hexdigest()

        manifest_data = {
            "artifact_id": "art_bad_hash",
            "tenant_id": "tenant1",
            "job_id": "job1",
            "artifact_type": "LORA_ADAPTER",
            "manifest_checksum": "1111111111111111111111111111111111111111111111111111111111111111",
            "files": {"weights.safetensors": {"sha256": w_sha, "size_bytes": 32}},
        }
        (art_dir / "manifest.json").write_text(json.dumps(manifest_data))

        with pytest.raises(ArtifactChecksumMismatchError, match="checksum mismatch"):
            store.verify_artifact(
                str(art_dir), "0000000000000000000000000000000000000000000000000000000000000000"
            )

    def test_delete_publication_idempotent(self, tmp_path: Path) -> None:
        store = LocalFilesystemArtifactStore(tmp_path)
        tmp_dir = store.begin_publication("art_del", str(uuid.uuid4()), "job_del")
        assert tmp_dir.exists()
        store.delete_publication(tmp_dir)
        assert not tmp_dir.exists()
        # Second call is a safe no-op
        store.delete_publication(tmp_dir)

    def test_list_artifacts_tenant_isolation(self, tmp_path: Path) -> None:
        store = LocalFilesystemArtifactStore(tmp_path)
        t1 = str(uuid.uuid4())
        t2 = str(uuid.uuid4())
        job = "job_shared_name"

        # Publish artifact for tenant 1
        d1 = store.begin_publication("art_t1", t1, job)
        (d1 / "manifest.json").write_text("{}")
        store.publish_atomically(d1, str(tmp_path / t1.replace("-", "_") / job / "art_t1"))

        # Publish artifact for tenant 2
        d2 = store.begin_publication("art_t2", t2, job)
        (d2 / "manifest.json").write_text("{}")
        store.publish_atomically(d2, str(tmp_path / t2.replace("-", "_") / job / "art_t2"))

        t1_artifacts = store.list_artifacts(t1, job)
        t2_artifacts = store.list_artifacts(t2, job)

        assert len(t1_artifacts) == 1
        assert "art_t1" in t1_artifacts[0]
        assert len(t2_artifacts) == 1
        assert "art_t2" in t2_artifacts[0]


# ────────────────────────────────────────────────────────────────────────────
# ArtifactPublisher 11-Step Protocol Tests
# ────────────────────────────────────────────────────────────────────────────


class TestArtifactPublisher:
    def test_full_successful_publication(self, tmp_path: Path) -> None:
        store = LocalFilesystemArtifactStore(tmp_path)
        publisher = ArtifactPublisher(store)
        t_id = uuid.uuid4()
        job_id = "job_pub_success"
        art_id = "art_pub_success"

        tmp_dir = publisher.begin_publication(art_id, t_id, job_id)
        safetensors_file = tmp_dir / "adapter_model.safetensors"
        _make_dummy_safetensors(safetensors_file, meta={"peft": "lora"})
        config_file = tmp_dir / "adapter_config.json"
        config_file.write_text('{"r": 8, "lora_alpha": 16}', encoding="utf-8")

        result = publisher.publish(
            artifact_id=art_id,
            tenant_id=t_id,
            job_id=job_id,
            artifact_type=ArtifactType.LORA_ADAPTER,
            tmp_dir=tmp_dir,
        )

        assert isinstance(result, PublicationResult)
        assert result.artifact_type == ArtifactType.LORA_ADAPTER
        assert result.file_count == 2
        assert len(result.manifest_checksum) == 64
        assert "adapter_model.safetensors" in result.file_manifest
        assert "adapter_config.json" in result.file_manifest
        assert "adapter_model.safetensors" in result.safetensors_headers

        # Verify on-disk published directory
        final_path = Path(result.final_uri)
        assert final_path.exists()
        assert (final_path / "manifest.json").exists()
        assert (final_path / "adapter_model.safetensors").exists()
        assert (final_path / "adapter_config.json").exists()

    def test_publish_empty_directory_raises(self, tmp_path: Path) -> None:
        store = LocalFilesystemArtifactStore(tmp_path)
        publisher = ArtifactPublisher(store)
        t_id = uuid.uuid4()
        job_id = "job_empty"
        art_id = "art_empty"

        tmp_dir = publisher.begin_publication(art_id, t_id, job_id)
        with pytest.raises(ArtifactPublicationError, match="directory is empty"):
            publisher.publish(
                artifact_id=art_id,
                tenant_id=t_id,
                job_id=job_id,
                artifact_type=ArtifactType.LORA_ADAPTER,
                tmp_dir=tmp_dir,
            )

    def test_publish_blocked_extension_rejected(self, tmp_path: Path) -> None:
        store = LocalFilesystemArtifactStore(tmp_path)
        publisher = ArtifactPublisher(store)
        t_id = uuid.uuid4()
        job_id = "job_blocked"
        art_id = "art_blocked"

        tmp_dir = publisher.begin_publication(art_id, t_id, job_id)
        (tmp_dir / "weights.pkl").write_bytes(b"pickle bytes")

        with pytest.raises(ArtifactPublicationError, match="Blocked file extension"):
            publisher.publish(
                artifact_id=art_id,
                tenant_id=t_id,
                job_id=job_id,
                artifact_type=ArtifactType.LORA_ADAPTER,
                tmp_dir=tmp_dir,
            )
