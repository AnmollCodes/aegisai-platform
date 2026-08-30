"""
AegisAI — Phase 8.4 Two-Phase Atomic Artifact Publication Engine

Implements the 11-step publication protocol from LLD Part 13.

Publication flow:
  1.  begin_publication()        → .tmp_chk_<artifact_id>/ created
  2.  write file(s) by caller    → caller writes bytes into tmp_dir
  3.  finalize_files()           → fsync every file fd + directory
  4.  validate_safetensors()     → parse header for every .safetensors
  5.  compute_sha256_streaming() → per-file SHA-256
  6.  build_file_manifest()      → deterministic {rel_path: {sha256, size}} dict
  7.  compute_manifest_checksum()→ SHA-256 over canonical manifest JSON
  8.  write manifest.json        → into tmp_dir (serialised canonical form)
  9.  verify_manifest_against_fs()→ re-read manifest and cross-check all files
  10. publish_atomically()       → os.replace(tmp_dir, final_dir)
  11. return PublicationResult   → (final_uri, manifest_checksum, file_manifest)

Failure invariants:
  crash at steps 1–9  → tmp_dir exists, final_dir absent → ORPHANED
  crash at step 10    → os.replace is atomic; either old or new wins
  crash after step 10 → final_dir exists but no DB row → REGISTER_PENDING
                        reconciler promotes to REGISTERED on sweep

Artifact integrity is established exclusively by SHA-256 hashes and atomic
filesystem operations.  No wall-clock time appears in any checksum.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID

from aegisai.training.artifacts.store import LocalFilesystemArtifactStore, TrainingArtifactStore
from aegisai.training.artifacts.verifier import (
    build_file_manifest,
    compute_manifest_checksum,
    compute_sha256_streaming,
    validate_safetensors_header,
)
from aegisai.training.contracts import CheckpointFileMetadata
from aegisai.training.enums import ArtifactType
from aegisai.training.errors import ArtifactPublicationError

# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PublicationResult:
    """Immutable result returned by ArtifactPublisher.publish().

    Contains everything needed to persist the artifact's DB registration row
    and respond to the calling service layer.
    """

    final_uri: str
    manifest_checksum: str
    file_manifest: dict[str, CheckpointFileMetadata]
    artifact_type: ArtifactType
    total_size_bytes: int
    file_count: int
    safetensors_headers: dict[str, dict[str, Any]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Publisher
# ---------------------------------------------------------------------------


class ArtifactPublisher:
    """Orchestrates two-phase atomic artifact publication.

    Caller is responsible for writing file bytes into the tmp_dir returned by
    begin_publication().  After writing, call publish() which performs steps
    3–11 of the protocol.

    Usage:
        publisher = ArtifactPublisher(store)
        tmp_dir = publisher.begin_publication(artifact_id, tenant_id, job_id)
        # Caller writes files into tmp_dir:
        (tmp_dir / "adapter_model.safetensors").write_bytes(weights_bytes)
        result = publisher.publish(
            artifact_id, tenant_id, job_id, artifact_type, tmp_dir
        )
    """

    def __init__(self, store: TrainingArtifactStore) -> None:
        self._store = store

    # ── Step 1: begin ─────────────────────────────────────────────────────

    def begin_publication(
        self,
        artifact_id: str,
        tenant_id: str | UUID,
        job_id: str,
    ) -> Path:
        """Create and return the temporary staging directory.

        Callers must write artifact files into this directory before
        calling publish().
        """
        return self._store.begin_publication(
            artifact_id=artifact_id,
            tenant_id=str(tenant_id),
            job_id=job_id,
        )

    # ── Steps 3–11: publish ───────────────────────────────────────────────

    def publish(
        self,
        artifact_id: str,
        tenant_id: str | UUID,
        job_id: str,
        artifact_type: ArtifactType,
        tmp_dir: Path,
    ) -> PublicationResult:
        """Execute steps 3–11 of the two-phase publication protocol.

        Steps 1–2 (begin_publication + file writing) must already be complete.

        Args:
            artifact_id: Unique identifier for this artifact (e.g. art_<uuid>).
            tenant_id:   Tenant UUID as string or UUID object.
            job_id:      Training job ID.
            artifact_type: ArtifactType enum value.
            tmp_dir:     Path returned by begin_publication().

        Returns:
            PublicationResult with final URI, manifest checksum, and file metadata.

        Raises:
            ArtifactPublicationError: on any protocol violation (empty dir,
                blocked extension, overwrite attempt, etc.)
            ArtifactChecksumMismatchError: if post-manifest verification fails.
        """
        tenant_str = str(tenant_id)

        # ── Step 3: fsync ──────────────────────────────────────────────────
        self._store.finalize_files(tmp_dir)

        # ── Steps 4–5: validate SafeTensors + per-file SHA-256 ────────────
        all_files = sorted(
            [p for p in tmp_dir.rglob("*") if p.is_file() and p.name != "manifest.json"],
            key=lambda p: p.name,
        )

        if not all_files:
            raise ArtifactPublicationError(
                f"Publication directory is empty for artifact_id={artifact_id!r}. "
                "At least one file must be written before publishing.",
                details={"tmp_dir": str(tmp_dir), "artifact_id": artifact_id},
            )

        safetensors_headers: dict[str, dict[str, Any]] = {}
        for file_path in all_files:
            if file_path.suffix.lower() == ".safetensors":
                header = validate_safetensors_header(file_path)
                safetensors_headers[file_path.name] = {
                    "metadata": header.metadata,
                    "tensor_keys": header.tensor_keys,
                    "header_length": header.header_length,
                }

        # ── Step 6: build file manifest ────────────────────────────────────
        file_manifest = build_file_manifest(all_files, tmp_dir)

        # ── Step 7: compute manifest checksum ──────────────────────────────
        manifest_checksum = compute_manifest_checksum(file_manifest)

        # ── Step 8: write manifest.json ────────────────────────────────────
        manifest_payload = {
            "artifact_id": artifact_id,
            "tenant_id": tenant_str,
            "job_id": job_id,
            "artifact_type": artifact_type.value,
            "manifest_checksum": manifest_checksum,
            "files": {
                rel_path: {
                    "sha256": meta.sha256,
                    "size_bytes": meta.size_bytes,
                }
                for rel_path, meta in sorted(file_manifest.items())
            },
            "safetensors_headers": safetensors_headers,
        }
        manifest_path = tmp_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest_payload, sort_keys=True, indent=2),
            encoding="utf-8",
        )

        # ── Step 9: verify manifest against filesystem ─────────────────────
        self._verify_manifest_against_fs(file_manifest, tmp_dir)

        # ── Step 10: atomic publish ────────────────────────────────────────
        # Build the final URI from the store.  For LocalFilesystemArtifactStore
        # this is the absolute path to the published directory.
        if isinstance(self._store, LocalFilesystemArtifactStore):
            t = str(tenant_id).lower().replace("-", "_")
            j = job_id.lower()
            a = artifact_id.lower()
            final_path = self._store.root / t / j / a
            final_uri = str(final_path)
        else:
            # For future remote store implementations, construct the URI via
            # the store's own naming convention.
            final_uri = f"artifact://{tenant_str}/{job_id}/{artifact_id}"

        self._store.publish_atomically(tmp_dir, final_uri)

        # ── Step 11: return result ─────────────────────────────────────────
        total_size = sum(m.size_bytes for m in file_manifest.values())
        return PublicationResult(
            final_uri=final_uri,
            manifest_checksum=manifest_checksum,
            file_manifest=file_manifest,
            artifact_type=artifact_type,
            total_size_bytes=total_size,
            file_count=len(file_manifest),
            safetensors_headers=safetensors_headers,
        )

    # ── Step 9 helper ─────────────────────────────────────────────────────

    def _verify_manifest_against_fs(
        self,
        file_manifest: dict[str, CheckpointFileMetadata],
        tmp_dir: Path,
    ) -> None:
        """Cross-check every manifest entry against the actual filesystem.

        Re-reads the SHA-256 for each file and compares it against the
        manifest entry computed in step 5.  This catches any race condition
        or write-back corruption that occurred between hashing and manifest
        generation.

        Raises ArtifactChecksumMismatchError if any file hash mismatches.
        """
        for rel_path, expected_meta in file_manifest.items():
            actual_path = tmp_dir / rel_path
            if not actual_path.exists():
                raise ArtifactPublicationError(
                    f"File {rel_path!r} was in manifest but is missing from {tmp_dir!r}.",
                    details={"rel_path": rel_path, "tmp_dir": str(tmp_dir)},
                )
            actual_sha256 = compute_sha256_streaming(actual_path)
            if actual_sha256 != expected_meta.sha256:
                from aegisai.training.errors import ArtifactChecksumMismatchError

                raise ArtifactChecksumMismatchError(
                    f"Pre-publish verification failed for {rel_path!r}: "
                    f"expected={expected_meta.sha256!r}, actual={actual_sha256!r}. "
                    "Possible write corruption or race condition.",
                    details={
                        "rel_path": rel_path,
                        "expected": expected_meta.sha256,
                        "actual": actual_sha256,
                    },
                )
