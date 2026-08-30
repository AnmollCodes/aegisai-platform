"""
test_safetensors_validation.py — Phase 8.4 SafeTensors Header Validation Tests

Tests the pure-Python SafeTensors header parser (no ML frameworks).
All tests construct synthetic binary SafeTensors file content using only
struct.pack and json.dumps — no weights, no actual model files.

Crash-boundary cases covered:
  - Valid header: accepted, correct keys/metadata returned
  - Truncated length prefix (< 8 bytes): rejected
  - header_length = 0: rejected
  - header_length > MAX_HEADER_BYTES: rejected
  - Header JSON is invalid UTF-8: rejected
  - Header JSON is not a JSON object (is a list): rejected
  - header_length longer than file: rejected (truncated read)
  - File with wrong extension called: rejected
  - File does not exist: rejected
  - Header with __metadata__ absent: accepted (empty dict)
  - Header with non-dict __metadata__: handled gracefully (skipped)
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from aegisai.training.artifacts.verifier import validate_safetensors_header
from aegisai.training.errors import ArtifactPublicationError

# ────────────────────────────────────────────────────────────────────────────
# Helpers — synthetic SafeTensors binary construction
# ────────────────────────────────────────────────────────────────────────────


def _write_safetensors(
    path: Path,
    header_dict: dict,
    *,
    corrupt_length: int | None = None,
    truncate_prefix_to: int | None = None,
) -> None:
    """Write a synthetic SafeTensors file with a well-formed or tampered header."""
    raw_header = json.dumps(header_dict).encode("utf-8")
    hlen = len(raw_header)

    with path.open("wb") as f:
        if truncate_prefix_to is not None:
            # Write fewer than 8 prefix bytes
            f.write(struct.pack("<Q", hlen)[:truncate_prefix_to])
        else:
            prefix_len = corrupt_length if corrupt_length is not None else hlen
            f.write(struct.pack("<Q", prefix_len))
            f.write(raw_header)


# ────────────────────────────────────────────────────────────────────────────
# Valid header tests
# ────────────────────────────────────────────────────────────────────────────


class TestValidSafeTensorsHeader:
    def test_minimal_valid_header(self, tmp_path: Path) -> None:
        """Header with no tensors and no __metadata__ is accepted."""
        f = tmp_path / "model.safetensors"
        _write_safetensors(f, {})
        header = validate_safetensors_header(f)
        assert header.tensor_keys == []
        assert header.metadata == {}

    def test_header_with_metadata(self, tmp_path: Path) -> None:
        """__metadata__ dict is correctly extracted."""
        f = tmp_path / "adapter.safetensors"
        _write_safetensors(
            f,
            {
                "__metadata__": {"model_type": "lora", "base_model": "mistral-7b"},
                "weight": {"dtype": "BF16", "shape": [4096, 4096], "data_offsets": [0, 33554432]},
            },
        )
        header = validate_safetensors_header(f)
        assert header.metadata == {"model_type": "lora", "base_model": "mistral-7b"}
        assert "weight" in header.tensor_keys
        assert "__metadata__" not in header.tensor_keys

    def test_header_length_returned(self, tmp_path: Path) -> None:
        """header_length in the returned struct matches the file prefix."""
        raw = json.dumps({"__metadata__": {"v": "1"}}).encode("utf-8")
        f = tmp_path / "m.safetensors"
        f.write_bytes(struct.pack("<Q", len(raw)) + raw)
        header = validate_safetensors_header(f)
        assert header.header_length == len(raw)

    def test_non_dict_metadata_handled_gracefully(self, tmp_path: Path) -> None:
        """If __metadata__ is not a dict, it is silently discarded."""
        f = tmp_path / "m.safetensors"
        _write_safetensors(f, {"__metadata__": ["not", "a", "dict"]})
        header = validate_safetensors_header(f)
        assert header.metadata == {}

    def test_many_tensor_keys(self, tmp_path: Path) -> None:
        """Large number of tensor keys are all captured."""
        tensors = {
            f"layer_{i}.weight": {"dtype": "F32", "shape": [10], "data_offsets": [0, 40]}
            for i in range(200)
        }
        f = tmp_path / "big.safetensors"
        _write_safetensors(f, tensors)
        header = validate_safetensors_header(f)
        assert len(header.tensor_keys) == 200


# ────────────────────────────────────────────────────────────────────────────
# Rejection / error cases
# ────────────────────────────────────────────────────────────────────────────


class TestSafeTensorsRejection:
    def test_wrong_extension_rejected(self, tmp_path: Path) -> None:
        """Non-.safetensors extension must raise ArtifactPublicationError."""
        f = tmp_path / "model.bin"
        f.write_bytes(b"\x00" * 64)
        with pytest.raises(ArtifactPublicationError, match="non-.safetensors"):
            validate_safetensors_header(f)

    def test_missing_file_rejected(self, tmp_path: Path) -> None:
        """Missing file must raise ArtifactPublicationError."""
        f = tmp_path / "ghost.safetensors"
        with pytest.raises(ArtifactPublicationError):
            validate_safetensors_header(f)

    def test_truncated_prefix_rejected(self, tmp_path: Path) -> None:
        """File with fewer than 8 prefix bytes must be rejected."""
        f = tmp_path / "short.safetensors"
        f.write_bytes(b"\x05\x00")  # only 2 bytes
        with pytest.raises(ArtifactPublicationError, match="too short"):
            validate_safetensors_header(f)

    def test_zero_header_length_rejected(self, tmp_path: Path) -> None:
        """header_length=0 must be rejected as out-of-bounds."""
        f = tmp_path / "zero.safetensors"
        f.write_bytes(struct.pack("<Q", 0))
        with pytest.raises(ArtifactPublicationError, match="out of sane bounds"):
            validate_safetensors_header(f)

    def test_enormous_header_length_rejected(self, tmp_path: Path) -> None:
        """header_length > MAX_HEADER_BYTES (100 MB) must be rejected."""
        f = tmp_path / "huge.safetensors"
        f.write_bytes(struct.pack("<Q", 200 * 1024 * 1024))  # 200 MB
        with pytest.raises(ArtifactPublicationError, match="out of sane bounds"):
            validate_safetensors_header(f)

    def test_truncated_header_body_rejected(self, tmp_path: Path) -> None:
        """header_length says 1000 bytes but file is only 20 bytes: truncated."""
        f = tmp_path / "truncated.safetensors"
        # Write a prefix claiming 1000 bytes, but only write 12 bytes of body
        f.write_bytes(struct.pack("<Q", 1000) + b"x" * 12)
        with pytest.raises(ArtifactPublicationError, match="truncated"):
            validate_safetensors_header(f)

    def test_invalid_utf8_header_rejected(self, tmp_path: Path) -> None:
        """Header body that is not valid UTF-8 must be rejected."""
        bad_body = b"\xff\xfe" * 50  # invalid UTF-8
        f = tmp_path / "badencode.safetensors"
        f.write_bytes(struct.pack("<Q", len(bad_body)) + bad_body)
        with pytest.raises(ArtifactPublicationError, match="malformed"):
            validate_safetensors_header(f)

    def test_non_object_json_rejected(self, tmp_path: Path) -> None:
        """Header that is a JSON array (not object) must be rejected."""
        raw = json.dumps(["not", "an", "object"]).encode("utf-8")
        f = tmp_path / "listjson.safetensors"
        f.write_bytes(struct.pack("<Q", len(raw)) + raw)
        with pytest.raises(ArtifactPublicationError, match="JSON object"):
            validate_safetensors_header(f)

    def test_truncated_prefix_bytes(self, tmp_path: Path) -> None:
        """4-byte prefix (not 8) must trigger 'too short' error."""
        f = tmp_path / "short2.safetensors"
        _write_safetensors(f, {}, truncate_prefix_to=4)
        with pytest.raises(ArtifactPublicationError, match="too short"):
            validate_safetensors_header(f)


# ────────────────────────────────────────────────────────────────────────────
# Streaming SHA-256
# ────────────────────────────────────────────────────────────────────────────


class TestStreamingHash:
    def test_known_value(self, tmp_path: Path) -> None:
        import hashlib

        from aegisai.training.artifacts.verifier import compute_sha256_streaming

        content = b"hello world"
        f = tmp_path / "data.bin"
        f.write_bytes(content)
        expected = hashlib.sha256(content).hexdigest()
        assert compute_sha256_streaming(f) == expected

    def test_empty_file(self, tmp_path: Path) -> None:
        import hashlib

        from aegisai.training.artifacts.verifier import compute_sha256_streaming

        f = tmp_path / "empty.bin"
        f.write_bytes(b"")
        expected = hashlib.sha256(b"").hexdigest()
        assert compute_sha256_streaming(f) == expected

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        from aegisai.training.artifacts.verifier import compute_sha256_streaming
        from aegisai.training.errors import ArtifactPublicationError

        with pytest.raises(ArtifactPublicationError):
            compute_sha256_streaming(tmp_path / "ghost.bin")

    def test_large_file_streamed(self, tmp_path: Path) -> None:
        """16 MB file must be hashed correctly via chunked reads."""
        import hashlib

        from aegisai.training.artifacts.verifier import compute_sha256_streaming

        data = bytes(range(256)) * (64 * 1024)  # 16 MB
        f = tmp_path / "large.bin"
        f.write_bytes(data)
        expected = hashlib.sha256(data).hexdigest()
        assert compute_sha256_streaming(f) == expected
