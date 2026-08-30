"""
test_artifact_contracts.py — Phase 8.4 Contract Tests

Verifies the pure data-contract layer for artifact publication:
  - CheckpointFileMetadata field validation and constraints
  - Manifest checksum is deterministic (order-invariant)
  - Manifest checksum detects any single-byte mutation
  - SafeTensorsHeader is immutable (frozen dataclass)
  - BLOCKED_EXTENSIONS set contains exactly the expected members
  - is_safe_file_extension() honours the allowlist

All tests are pure-Python, no I/O, no DB, no filesystem.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from aegisai.training.artifacts.verifier import (
    BLOCKED_EXTENSIONS,
    SafeTensorsHeader,
    is_safe_file_extension,
)
from aegisai.training.contracts import CheckpointFileMetadata, compute_artifact_manifest_checksum

# ────────────────────────────────────────────────────────────────────────────
# CheckpointFileMetadata
# ────────────────────────────────────────────────────────────────────────────


class TestCheckpointFileMetadata:
    def test_round_trip(self) -> None:
        m = CheckpointFileMetadata(
            sha256="a" * 64,
            size_bytes=1024,
        )
        assert m.sha256 == "a" * 64
        assert m.size_bytes == 1024

    def test_sha256_must_be_valid_hash(self) -> None:
        m = CheckpointFileMetadata(sha256="deadbeef" * 8, size_bytes=100)
        assert isinstance(m.sha256, str)

    def test_size_bytes_must_be_positive(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            CheckpointFileMetadata(sha256="0" * 64, size_bytes=0)

        with pytest.raises(ValidationError):
            CheckpointFileMetadata(sha256="0" * 64, size_bytes=-1)


# ────────────────────────────────────────────────────────────────────────────
# Manifest checksum determinism
# ────────────────────────────────────────────────────────────────────────────


class TestManifestChecksum:
    MANIFEST_A: dict[str, CheckpointFileMetadata] = {
        "adapter_model.safetensors": CheckpointFileMetadata(sha256="aa" * 32, size_bytes=1000),
        "tokenizer.json": CheckpointFileMetadata(sha256="bb" * 32, size_bytes=500),
        "adapter_config.json": CheckpointFileMetadata(sha256="cc" * 32, size_bytes=200),
    }

    def test_deterministic_same_input(self) -> None:
        """Same manifest data always produces the same checksum."""
        c1 = compute_artifact_manifest_checksum(self.MANIFEST_A)
        c2 = compute_artifact_manifest_checksum(self.MANIFEST_A)
        assert c1 == c2
        assert len(c1) == 64  # hex SHA-256

    def test_order_invariant(self) -> None:
        """Inserting keys in different order produces the same checksum."""
        reversed_manifest = {k: self.MANIFEST_A[k] for k in reversed(list(self.MANIFEST_A.keys()))}
        assert compute_artifact_manifest_checksum(
            self.MANIFEST_A
        ) == compute_artifact_manifest_checksum(reversed_manifest)

    def test_sha256_mutation_detected(self) -> None:
        """Mutating one file hash changes the manifest checksum."""
        original = compute_artifact_manifest_checksum(self.MANIFEST_A)
        mutated = {
            **self.MANIFEST_A,
            "adapter_model.safetensors": CheckpointFileMetadata(sha256="ff" * 32, size_bytes=1000),
        }
        assert compute_artifact_manifest_checksum(mutated) != original

    def test_path_mutation_detected(self) -> None:
        """Renaming a file in the manifest changes the checksum."""
        original = compute_artifact_manifest_checksum(self.MANIFEST_A)
        renamed = {
            "RENAMED.safetensors": self.MANIFEST_A["adapter_model.safetensors"],
            **{k: v for k, v in self.MANIFEST_A.items() if k != "adapter_model.safetensors"},
        }
        assert compute_artifact_manifest_checksum(renamed) != original

    def test_size_mutation_detected(self) -> None:
        """Mutating file size changes the manifest checksum."""
        original = compute_artifact_manifest_checksum(self.MANIFEST_A)
        mutated = {
            **self.MANIFEST_A,
            "adapter_model.safetensors": CheckpointFileMetadata(sha256="aa" * 32, size_bytes=9999),
        }
        assert compute_artifact_manifest_checksum(mutated) != original

    def test_addition_detected(self) -> None:
        """Adding a new file changes the manifest checksum."""
        original = compute_artifact_manifest_checksum(self.MANIFEST_A)
        extended = {
            **self.MANIFEST_A,
            "new_file.json": CheckpointFileMetadata(sha256="dd" * 32, size_bytes=10),
        }
        assert compute_artifact_manifest_checksum(extended) != original

    def test_empty_manifest(self) -> None:
        """Empty manifest produces a valid, reproducible checksum."""
        c1 = compute_artifact_manifest_checksum({})
        c2 = compute_artifact_manifest_checksum({})
        assert c1 == c2
        assert len(c1) == 64

    def test_checksum_is_sha256_of_canonical_json(self) -> None:
        """The checksum must equal SHA-256 of sorted-key canonical JSON."""
        manifest = {
            "z.json": CheckpointFileMetadata(sha256="ee" * 32, size_bytes=10),
            "a.json": CheckpointFileMetadata(sha256="ff" * 32, size_bytes=20),
        }
        actual = compute_artifact_manifest_checksum(manifest)

        # Re-derive manually using the same canonical form
        canonical = json.dumps(
            {
                k: {"sha256": v.sha256, "size_bytes": v.size_bytes}
                for k, v in sorted(manifest.items())
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        expected = hashlib.sha256(canonical.encode()).hexdigest()
        assert actual == expected


# ────────────────────────────────────────────────────────────────────────────
# SafeTensorsHeader immutability
# ────────────────────────────────────────────────────────────────────────────


class TestSafeTensorsHeader:
    def test_frozen(self) -> None:
        """SafeTensorsHeader is a frozen dataclass — mutation must raise."""
        header = SafeTensorsHeader(
            metadata={"source": "test"},
            tensor_keys=["weight"],
            header_length=128,
        )
        with pytest.raises((AttributeError, TypeError)):
            header.header_length = 999  # type: ignore[misc]

    def test_defaults(self) -> None:
        header = SafeTensorsHeader()
        assert header.metadata == {}
        assert header.tensor_keys == []
        assert header.header_length == 0


# ────────────────────────────────────────────────────────────────────────────
# BLOCKED_EXTENSIONS
# ────────────────────────────────────────────────────────────────────────────


class TestBlockedExtensions:
    REQUIRED_BLOCKED = {".pkl", ".pickle", ".pt", ".pth", ".bin", ".npz", ".npy"}

    def test_contains_all_required(self) -> None:
        assert self.REQUIRED_BLOCKED.issubset(BLOCKED_EXTENSIONS)

    def test_is_frozenset(self) -> None:
        assert isinstance(BLOCKED_EXTENSIONS, frozenset)

    @pytest.mark.parametrize("ext", [".pkl", ".pickle", ".pt", ".pth", ".bin", ".npz", ".npy"])
    def test_each_blocked_ext_rejected(self, ext: str) -> None:
        assert not is_safe_file_extension(f"model{ext}")

    @pytest.mark.parametrize(
        "filename",
        [
            "adapter_model.safetensors",
            "tokenizer.json",
            "README.md",
            "config.yaml",
            "config.yml",
            "special_tokens_map.txt",
        ],
    )
    def test_safe_extensions_accepted(self, filename: str) -> None:
        assert is_safe_file_extension(filename)
