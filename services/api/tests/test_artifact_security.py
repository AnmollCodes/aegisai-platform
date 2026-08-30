"""
test_artifact_security.py — Phase 8.4 Security & Adversarial Attack Tests

Tests:
  - Path traversal attack vectors (relative, absolute, UNC, null bytes, shell metas)
  - Symlink escape protection
  - Malicious file extensions (pickle, pytorch, numpy, mixed case)
  - SafeTensors header size bombs / malformed payload attacks
  - Strict tenant boundary enforcement
"""

from __future__ import annotations

import struct
import uuid
from pathlib import Path

import pytest

from aegisai.training.artifacts.publisher import ArtifactPublisher
from aegisai.training.artifacts.store import LocalFilesystemArtifactStore
from aegisai.training.artifacts.verifier import (
    assert_safe_extension,
    is_safe_file_extension,
    validate_safetensors_header,
)
from aegisai.training.enums import ArtifactType
from aegisai.training.errors import ArtifactPublicationError

# ────────────────────────────────────────────────────────────────────────────
# Path Traversal & Identifier Sanitization
# ────────────────────────────────────────────────────────────────────────────


class TestPathTraversalSecurity:
    @pytest.mark.parametrize(
        "bad_tenant",
        [
            "../escaped",
            "..\\escaped",
            "../../root",
            "/etc/passwd",
            "C:\\Windows\\System32",
            "\\\\attacker_server\\share",
            "tenant\x00evil",
            "tenant;rm -rf /",
            "tenant`whoami`",
            "tenant$VAR",
            "tenant id with spaces",
            "tenant!@#$%",
        ],
    )
    def test_malicious_tenant_id_rejected(self, tmp_path: Path, bad_tenant: str) -> None:
        store = LocalFilesystemArtifactStore(tmp_path)
        with pytest.raises(ArtifactPublicationError):
            store.begin_publication(artifact_id="art_1", tenant_id=bad_tenant, job_id="job_1")

    @pytest.mark.parametrize(
        "bad_job_or_art",
        [
            "../evil_job",
            "..\\evil_art",
            "job/../../root",
            "/absolute/job",
            "art\x00null",
            "job with space",
            "art*wildcard",
            "art;echo pwned",
        ],
    )
    def test_malicious_job_or_artifact_id_rejected(
        self, tmp_path: Path, bad_job_or_art: str
    ) -> None:
        store = LocalFilesystemArtifactStore(tmp_path)
        t_id = str(uuid.uuid4())
        with pytest.raises(ArtifactPublicationError):
            store.begin_publication(artifact_id=bad_job_or_art, tenant_id=t_id, job_id="job_1")

        with pytest.raises(ArtifactPublicationError):
            store.begin_publication(artifact_id="art_1", tenant_id=t_id, job_id=bad_job_or_art)

    def test_delete_publication_prevents_escape_outside_root(self, tmp_path: Path) -> None:
        store = LocalFilesystemArtifactStore(tmp_path / "art_store")
        outside_file = tmp_path / "sensitive_file.txt"
        outside_file.write_text("critical system data")

        # Attempting to delete path outside store root must raise ArtifactPublicationError
        with pytest.raises(ArtifactPublicationError, match="outside the artifact root"):
            store.delete_publication(outside_file)

        assert outside_file.exists()  # Ensure file was not touched


# ────────────────────────────────────────────────────────────────────────────
# Blocked File Extensions & Serialization Deserialization Traps
# ────────────────────────────────────────────────────────────────────────────


class TestBlockedExtensionsAndPayloadSecurity:
    @pytest.mark.parametrize(
        "ext",
        [
            ".pkl",
            ".PKL",
            ".pickle",
            ".PICKLE",
            ".pt",
            ".PT",
            ".pth",
            ".PTH",
            ".bin",
            ".BIN",
            ".npz",
            ".NPZ",
            ".npy",
            ".NPY",
        ],
    )
    def test_blocked_extensions_rejected(self, ext: str) -> None:
        assert not is_safe_file_extension(f"model{ext}")
        with pytest.raises(ArtifactPublicationError, match="Blocked file extension"):
            assert_safe_extension(Path(f"/tmp/model{ext}"))

    def test_publisher_rejects_nested_blocked_extension(self, tmp_path: Path) -> None:
        store = LocalFilesystemArtifactStore(tmp_path)
        publisher = ArtifactPublisher(store)
        t_id = uuid.uuid4()
        tmp_dir = publisher.begin_publication("art_nested", t_id, "job_nested")

        # Put a hidden / nested pickle file in subdirectory
        sub = tmp_dir / "subdir"
        sub.mkdir()
        (sub / "exploit.pt").write_bytes(b"\x80\x04\x95...")

        with pytest.raises(ArtifactPublicationError, match="Blocked file extension"):
            publisher.publish(
                artifact_id="art_nested",
                tenant_id=t_id,
                job_id="job_nested",
                artifact_type=ArtifactType.LORA_ADAPTER,
                tmp_dir=tmp_dir,
            )


# ────────────────────────────────────────────────────────────────────────────
# SafeTensors Header Bomb & Malicious JSON Attacks
# ────────────────────────────────────────────────────────────────────────────


class TestSafeTensorsHeaderAttacks:
    def test_gigabyte_header_length_bomb_rejected_without_oom(self, tmp_path: Path) -> None:
        """A file declaring 50 GB header length is rejected instantly before allocation."""
        bomb_file = tmp_path / "header_bomb.safetensors"
        with bomb_file.open("wb") as f:
            # 50 GB = 53687091200
            f.write(struct.pack("<Q", 53687091200))
            f.write(b"tiny body")

        with pytest.raises(ArtifactPublicationError, match="out of sane bounds"):
            validate_safetensors_header(bomb_file)

    def test_zero_byte_file_rejected(self, tmp_path: Path) -> None:
        empty_sf = tmp_path / "empty.safetensors"
        empty_sf.write_bytes(b"")
        with pytest.raises(ArtifactPublicationError, match="too short"):
            validate_safetensors_header(empty_sf)

    def test_json_recursion_or_null_bytes_in_header(self, tmp_path: Path) -> None:
        bad_json = tmp_path / "bad_json.safetensors"
        raw_header = b'{"__metadata__": "\x00\x01\x02\xff"}'
        with bad_json.open("wb") as f:
            f.write(struct.pack("<Q", len(raw_header)))
            f.write(raw_header)

        # Invalid UTF-8 decode error is caught cleanly
        with pytest.raises(ArtifactPublicationError, match="malformed"):
            validate_safetensors_header(bad_json)
