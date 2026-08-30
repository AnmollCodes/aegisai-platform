"""
AegisAI — Phase 8.4 SafeTensors Verifier & Cryptographic Hash Utilities

Pure-function module.  Zero ML framework dependencies (no PyTorch, no
transformers).  SafeTensors header parsing uses only the Python standard
library (struct + json).

The SafeTensors binary format:
  [0:8]          — little-endian uint64: header_length (N)
  [8:8+N]        — UTF-8 JSON: header dict containing tensor metadata
  [8+N:]         — raw tensor data bytes (NOT loaded here)

We only read the first 8 + N bytes, validate the JSON, and return the
__metadata__ sub-dict.  We never deserialize tensor data.

Blocked file extensions (rejected before any processing):
  .pkl .pickle .pt .pth .bin .npz .npy

These formats support arbitrary Python object serialisation and MUST NOT
be accepted as training artifacts.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aegisai.training.contracts import CheckpointFileMetadata, compute_artifact_manifest_checksum
from aegisai.training.errors import (
    ArtifactChecksumMismatchError,
    ArtifactPublicationError,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BLOCKED_EXTENSIONS: frozenset[str] = frozenset(
    {".pkl", ".pickle", ".pt", ".pth", ".bin", ".npz", ".npy"}
)

_SAFETENSORS_EXT = ".safetensors"

# Maximum header size we will read (100 MB) — protects against malformed files
# that set an absurdly large header_length.
_MAX_HEADER_BYTES = 100 * 1024 * 1024  # 100 MB

# Streaming hash chunk size — 8 MB; keeps peak memory bounded for large files.
_HASH_CHUNK = 8 * 1024 * 1024


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SafeTensorsHeader:
    """Parsed metadata extracted from a SafeTensors file header.

    Contains only the __metadata__ dict and the list of declared tensor
    keys.  Raw tensor bytes are never loaded.
    """

    metadata: dict[str, str] = field(default_factory=dict)
    tensor_keys: list[str] = field(default_factory=list)
    header_length: int = 0


# ---------------------------------------------------------------------------
# Extension safety
# ---------------------------------------------------------------------------


def is_safe_file_extension(filename: str) -> bool:
    """Return True if filename has a permitted extension.

    Permitted: .safetensors, .json, .txt, .md, .yaml, .yml
    Blocked: anything in BLOCKED_EXTENSIONS

    This is NOT a security boundary on its own — all .safetensors files
    are further validated by validate_safetensors_header().
    """
    suffix = Path(filename).suffix.lower()
    return suffix not in BLOCKED_EXTENSIONS


def assert_safe_extension(path: Path) -> None:
    """Raise ArtifactPublicationError if the file extension is blocked."""
    suffix = path.suffix.lower()
    if suffix in BLOCKED_EXTENSIONS:
        raise ArtifactPublicationError(
            f"Blocked file extension {suffix!r} rejected for {path.name!r}. "
            "Only SafeTensors (.safetensors) and metadata files are accepted.",
            details={"path": str(path), "extension": suffix},
        )


# ---------------------------------------------------------------------------
# SafeTensors header validation
# ---------------------------------------------------------------------------


def validate_safetensors_header(path: Path) -> SafeTensorsHeader:
    """Parse and validate the header of a SafeTensors file.

    Reads only the 8-byte length prefix and the JSON header — tensor data
    is never loaded.

    Returns a SafeTensorsHeader with the __metadata__ dict and tensor keys.

    Raises:
        ArtifactPublicationError: if the file is not a valid SafeTensors file,
            the header length is out of bounds, the header JSON is malformed,
            or the extension is not .safetensors.
    """
    if path.suffix.lower() != _SAFETENSORS_EXT:
        raise ArtifactPublicationError(
            f"validate_safetensors_header called on non-.safetensors file: {path.name!r}",
            details={"path": str(path), "suffix": path.suffix},
        )

    try:
        with path.open("rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) < 8:
                raise ArtifactPublicationError(
                    f"SafeTensors file too short to contain a valid header: {path.name!r}",
                    details={"path": str(path), "bytes_read": len(raw_len)},
                )

            (header_length,) = struct.unpack("<Q", raw_len)

            if header_length == 0 or header_length > _MAX_HEADER_BYTES:
                raise ArtifactPublicationError(
                    f"SafeTensors header_length {header_length} is out of sane bounds "
                    f"[1, {_MAX_HEADER_BYTES}] for file {path.name!r}",
                    details={"path": str(path), "header_length": header_length},
                )

            raw_header = fh.read(header_length)
            if len(raw_header) < header_length:
                raise ArtifactPublicationError(
                    f"SafeTensors file truncated: expected {header_length} header bytes, "
                    f"read {len(raw_header)} for {path.name!r}",
                    details={"path": str(path)},
                )

    except OSError as exc:
        raise ArtifactPublicationError(
            f"Cannot read SafeTensors file {path.name!r}: {exc}",
            details={"path": str(path)},
            cause=exc,
        ) from exc

    try:
        header_dict: Any = json.loads(raw_header.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ArtifactPublicationError(
            f"SafeTensors header JSON is malformed in {path.name!r}: {exc}",
            details={"path": str(path)},
            cause=exc,
        ) from exc

    if not isinstance(header_dict, dict):
        raise ArtifactPublicationError(
            f"SafeTensors header must be a JSON object, got "
            f"{type(header_dict).__name__!r} in {path.name!r}",
            details={"path": str(path)},
        )

    metadata: dict[str, str] = {}
    meta_raw = header_dict.get("__metadata__", {})
    if isinstance(meta_raw, dict):
        metadata = {str(k): str(v) for k, v in meta_raw.items()}

    tensor_keys = [k for k in header_dict if k != "__metadata__"]

    return SafeTensorsHeader(
        metadata=metadata,
        tensor_keys=tensor_keys,
        header_length=header_length,
    )


# ---------------------------------------------------------------------------
# SHA-256 streaming hash
# ---------------------------------------------------------------------------


def compute_sha256_streaming(path: Path) -> str:
    """Compute SHA-256 of a file using 8 MB streaming reads.

    Never loads the entire file into memory.  Suitable for multi-GB
    SafeTensors weight files.

    Raises:
        ArtifactPublicationError: if the file cannot be read.
    """
    sha = hashlib.sha256()
    try:
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(_HASH_CHUNK)
                if not chunk:
                    break
                sha.update(chunk)
    except OSError as exc:
        raise ArtifactPublicationError(
            f"Cannot read file for SHA-256 computation: {path.name!r}: {exc}",
            details={"path": str(path)},
            cause=exc,
        ) from exc
    return sha.hexdigest()


def verify_file_hash(path: Path, expected_sha256: str) -> bool:
    """Return True iff the file's SHA-256 matches expected_sha256.

    Uses streaming reads; raises ArtifactChecksumMismatchError if the
    hash does not match.
    """
    actual = compute_sha256_streaming(path)
    if actual != expected_sha256:
        raise ArtifactChecksumMismatchError(
            f"SHA-256 mismatch for {path.name!r}: expected={expected_sha256!r}, actual={actual!r}",
            details={"path": str(path), "expected": expected_sha256, "actual": actual},
        )
    return True


# ---------------------------------------------------------------------------
# Manifest construction
# ---------------------------------------------------------------------------


def build_file_manifest(
    files: list[Path],
    base_dir: Path,
) -> dict[str, CheckpointFileMetadata]:
    """Build a deterministic file manifest dict for all files in a directory.

    For each file, computes SHA-256 and records the size.  Keys are
    POSIX-style relative paths (forward slashes, no leading slash) relative
    to base_dir.

    Raises ArtifactPublicationError if any file is not underneath base_dir,
    or if any file extension is blocked.
    """
    manifest: dict[str, CheckpointFileMetadata] = {}
    for file_path in files:
        # Resolve to absolute canonical path before taking relative
        resolved = file_path.resolve()
        base_resolved = base_dir.resolve()
        try:
            rel = resolved.relative_to(base_resolved)
        except ValueError as exc:
            raise ArtifactPublicationError(
                f"File {file_path!r} is not inside the expected directory {base_dir!r}",
                details={"file": str(file_path), "base": str(base_dir)},
                cause=exc,
            ) from exc

        rel_posix = rel.as_posix()
        assert_safe_extension(file_path)

        sha256 = compute_sha256_streaming(resolved)
        size_bytes = resolved.stat().st_size

        manifest[rel_posix] = CheckpointFileMetadata(sha256=sha256, size_bytes=size_bytes)

    return manifest


def compute_manifest_checksum(manifest: dict[str, CheckpointFileMetadata]) -> str:
    """Compute a deterministic SHA-256 over the full file manifest.

    Delegates to the canonical implementation in contracts.py which sorts
    keys and uses compact JSON serialisation, guaranteeing:
      - same manifest data → same checksum
      - field reorder → same checksum
      - any mutation to any file hash or path → different checksum
    """
    return compute_artifact_manifest_checksum(manifest)
