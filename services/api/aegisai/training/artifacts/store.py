r"""
AegisAI — Phase 8.4 Training Artifact Store Abstraction & Local Implementation

Provides:
  TrainingArtifactStore  — Protocol / abstract interface
  LocalFilesystemArtifactStore — Concrete V1 filesystem implementation

PATH SAFETY INVARIANTS
======================
All artifact paths are derived from trusted identifiers only.  Every path
component is validated against a strict allowlist [a-z0-9_-] before use.
The computed path is resolved and checked to be strictly inside the configured
root directory, preventing traversal even on Windows with backslash variations.

Symlinks are followed only to their resolved target; if the target escapes the
root, the operation is rejected.

The following are explicitly rejected:
  - Absolute paths in any identifier
  - Sequences containing ../ or ..\
  - UNC paths (\\server\share)
  - Null bytes (\x00)
  - Identifiers containing characters outside [a-z0-9_-]
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Protocol, runtime_checkable

from aegisai.training.errors import ArtifactPublicationError

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# All path components (tenant_id str, job_id, artifact_id) must match this.
# UUIDs are already lowercase hex with hyphens; job_ids include underscores.
_SAFE_COMPONENT_RE = re.compile(r"^[a-z0-9_\-]+$")

# Temporary directory prefix used during two-phase publication.
_TMP_PREFIX = ".tmp_chk_"


# ---------------------------------------------------------------------------
# Path validation helpers
# ---------------------------------------------------------------------------


def _validate_component(value: str, field_name: str) -> str:
    """Validate a single path component against the safe identifier allowlist.

    Raises ArtifactPublicationError if the value contains any disallowed
    character or escape sequence.
    """
    if not value:
        raise ArtifactPublicationError(
            f"Artifact path component {field_name!r} must not be empty.",
            details={"field": field_name},
        )
    if "\x00" in value:
        raise ArtifactPublicationError(
            f"Null byte in artifact path component {field_name!r}.",
            details={"field": field_name, "value": repr(value)},
        )
    # Strip the art_ / job_ / pub_ prefixes before checking chars, since those
    # include underscores and are trusted server-generated prefixes.
    check_value = value
    if not _SAFE_COMPONENT_RE.match(check_value):
        raise ArtifactPublicationError(
            f"Artifact path component {field_name!r}={value!r} contains characters "
            "outside the allowed set [a-z0-9_-]. Rejecting to prevent path traversal.",
            details={"field": field_name, "value": value},
        )
    return value


def _assert_inside_root(path: Path, root: Path) -> None:
    """Raise ArtifactPublicationError if path resolves outside root.

    Handles symlinks, relative components, and UNC paths via Path.resolve().
    """
    resolved = path.resolve()
    root_resolved = root.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ArtifactPublicationError(
            f"Resolved path {resolved!r} is outside the artifact root {root_resolved!r}. "
            "Possible path traversal attempt.",
            details={"path": str(resolved), "root": str(root_resolved)},
            cause=exc,
        ) from exc


# ---------------------------------------------------------------------------
# Protocol / Abstract Interface
# ---------------------------------------------------------------------------


@runtime_checkable
class TrainingArtifactStore(Protocol):
    """Protocol defining the artifact storage interface.

    Concrete implementations must satisfy all methods.  The interface is
    intentionally coarse-grained to support both local filesystem and future
    remote object storage backends without leaking backend details into the
    publisher or service layers.
    """

    def begin_publication(
        self,
        artifact_id: str,
        tenant_id: str,
        job_id: str,
    ) -> Path:
        """Create and return a temporary staging directory for a new publication.

        The returned directory is exclusive to this artifact_id.  Files must
        be written here before calling finalize_files() and publish_atomically().

        The directory name follows the pattern: .tmp_chk_<artifact_id>/
        """
        ...

    def finalize_files(self, tmp_dir: Path) -> None:
        """fsync all files in tmp_dir and the directory entry itself.

        Must be called after all files have been written and before
        publish_atomically().  Ensures that data is durable on the underlying
        storage medium before the atomic rename.
        """
        ...

    def publish_atomically(self, tmp_dir: Path, final_uri: str) -> None:
        """Atomically rename tmp_dir to the final artifact path.

        On POSIX systems this is a single os.rename() which is guaranteed
        atomic by the kernel.  On Windows, os.replace() provides the same
        guarantee within the same filesystem.

        Raises ArtifactPublicationError if final_uri already exists
        (overwrite protection) or if the rename fails for any other reason.
        """
        ...

    def verify_artifact(self, storage_uri: str, manifest_checksum: str) -> bool:
        """Verify that the artifact at storage_uri matches the manifest checksum.

        Returns True on success.  Raises ArtifactChecksumMismatchError on
        mismatch or ArtifactPublicationError if the path is missing.
        """
        ...

    def delete_publication(self, path: str | Path) -> None:
        """Delete a temporary or orphaned publication directory.

        Safe to call on non-existent paths (idempotent).  Must never delete
        a path outside the artifact root.
        """
        ...

    def list_artifacts(self, tenant_id: str, job_id: str) -> list[str]:
        """Return a list of storage_uris for all published artifacts for a job.

        Results are scoped strictly to tenant_id/job_id.  An empty list is
        returned if no artifacts exist.
        """
        ...


# ---------------------------------------------------------------------------
# Concrete V1: Local Filesystem Implementation
# ---------------------------------------------------------------------------


class LocalFilesystemArtifactStore:
    """Local filesystem artifact store — V1 single-node implementation.

    Path layout:
        <root>/<tenant_id>/<job_id>/<artifact_id>/         ← final
        <root>/<tenant_id>/<job_id>/.tmp_chk_<artifact_id>/  ← staging

    tenant_id is normalised to a lowercase string (UUID without hyphens for
    path safety, but UUIDs with hyphens are also accepted since hyphens are
    in the allowlist).
    """

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root).resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    # ── Internal helpers ──────────────────────────────────────────────────

    def _tenant_job_dir(self, tenant_id: str, job_id: str) -> Path:
        """Construct and validate the tenant/job directory path."""
        t = _validate_component(str(tenant_id).lower().replace("-", "_"), "tenant_id")
        j = _validate_component(job_id.lower(), "job_id")
        path = self._root / t / j
        _assert_inside_root(path, self._root)
        return path

    def _final_path(self, tenant_id: str, job_id: str, artifact_id: str) -> Path:
        """Construct the final published artifact directory path."""
        a = _validate_component(artifact_id.lower(), "artifact_id")
        base = self._tenant_job_dir(tenant_id, job_id)
        path = base / a
        _assert_inside_root(path, self._root)
        return path

    def _tmp_path(self, tenant_id: str, job_id: str, artifact_id: str) -> Path:
        """Construct the temporary staging directory path."""
        a = _validate_component(artifact_id.lower(), "artifact_id")
        base = self._tenant_job_dir(tenant_id, job_id)
        path = base / f"{_TMP_PREFIX}{a}"
        _assert_inside_root(path, self._root)
        return path

    def _uri_to_path(self, storage_uri: str) -> Path:
        """Convert a storage_uri (absolute path string) back to a Path.

        Only accepts paths that resolve inside the artifact root.
        """
        path = Path(storage_uri).resolve()
        _assert_inside_root(path, self._root)
        return path

    # ── Protocol implementation ───────────────────────────────────────────

    def begin_publication(
        self,
        artifact_id: str,
        tenant_id: str,
        job_id: str,
    ) -> Path:
        """Create a fresh temporary staging directory for the publication."""
        tmp_dir = self._tmp_path(tenant_id, job_id, artifact_id)
        if tmp_dir.exists():
            # Stale tmp dir from a previous crashed attempt — purge it first.
            shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=False)
        return tmp_dir

    def finalize_files(self, tmp_dir: Path) -> None:
        """fsync every file in tmp_dir and then fsync the directory itself."""
        _assert_inside_root(tmp_dir, self._root)

        for file_path in tmp_dir.rglob("*"):
            if file_path.is_file():
                try:
                    fd = os.open(str(file_path), os.O_RDONLY)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                except OSError:
                    # Some platforms (e.g. Windows virtual fs) may not support
                    # fsync on every file type — log but do not abort.
                    pass

        # fsync the directory entry to persist the directory structure.
        try:
            dir_fd = os.open(str(tmp_dir), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except (OSError, NotImplementedError):
            # Windows does not support O_RDONLY on directories via os.open;
            # directory sync is best-effort on non-POSIX systems.
            pass

    def publish_atomically(self, tmp_dir: Path, final_uri: str) -> None:
        """Rename tmp_dir → final_uri atomically.

        Raises ArtifactPublicationError if final_uri already exists (overwrite
        protection for immutable registered artifacts).
        """
        _assert_inside_root(tmp_dir, self._root)
        final_path = self._uri_to_path(final_uri)
        _assert_inside_root(final_path, self._root)

        if final_path.exists():
            raise ArtifactPublicationError(
                f"Artifact at {final_uri!r} already exists. "
                "Overwriting a registered artifact is forbidden.",
                details={"final_uri": final_uri},
            )

        final_path.parent.mkdir(parents=True, exist_ok=True)
        os.replace(str(tmp_dir), str(final_path))

    def verify_artifact(self, storage_uri: str, manifest_checksum: str) -> bool:
        """Verify the manifest.json in the published directory matches the checksum."""
        import hashlib
        import json

        final_path = self._uri_to_path(storage_uri)
        manifest_path = final_path / "manifest.json"

        if not manifest_path.exists():
            from aegisai.training.errors import ArtifactNotFoundError

            raise ArtifactNotFoundError(
                f"manifest.json not found at {storage_uri!r}",
                details={"storage_uri": storage_uri},
            )

        raw = manifest_path.read_bytes()
        try:
            manifest_dict = json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            from aegisai.training.errors import ArtifactChecksumMismatchError

            raise ArtifactChecksumMismatchError(
                f"manifest.json at {storage_uri!r} is not valid JSON.",
                details={"storage_uri": storage_uri},
                cause=exc,
            ) from exc

        if not isinstance(manifest_dict, dict):
            from aegisai.training.errors import ArtifactChecksumMismatchError

            raise ArtifactChecksumMismatchError(
                f"manifest.json at {storage_uri!r} must be a JSON object.",
                details={"storage_uri": storage_uri},
            )

        allowed_keys = {
            "artifact_id",
            "tenant_id",
            "job_id",
            "artifact_type",
            "manifest_checksum",
            "files",
            "safetensors_headers",
        }
        unknown_keys = set(manifest_dict.keys()) - allowed_keys
        if unknown_keys:
            from aegisai.training.errors import ArtifactChecksumMismatchError

            raise ArtifactChecksumMismatchError(
                f"manifest.json at {storage_uri!r} contains "
                f"unauthorized/injected fields: {unknown_keys!r}.",
                details={"storage_uri": storage_uri, "unknown_keys": list(unknown_keys)},
            )

        # Validate stored manifest_checksum matches expected
        declared_manifest_checksum = manifest_dict.get("manifest_checksum", "")
        raw_manifest_sha = hashlib.sha256(raw).hexdigest()

        # If caller passed manifest_checksum, it can match declared_manifest_checksum
        # or the raw file sha256
        if (
            manifest_checksum
            and manifest_checksum != declared_manifest_checksum
            and manifest_checksum != raw_manifest_sha
        ):
            from aegisai.training.errors import ArtifactChecksumMismatchError

            raise ArtifactChecksumMismatchError(
                f"manifest.json checksum mismatch at {storage_uri!r}: "
                f"expected={manifest_checksum!r}, declared={declared_manifest_checksum!r}",
                details={
                    "storage_uri": storage_uri,
                    "expected": manifest_checksum,
                    "declared": declared_manifest_checksum,
                },
            )

        # Re-derive manifest checksum from declared file entries
        from aegisai.training.artifacts.verifier import (
            assert_safe_extension,
            compute_manifest_checksum,
            compute_sha256_streaming,
            validate_safetensors_header,
        )
        from aegisai.training.contracts import CheckpointFileMetadata

        raw_files = manifest_dict.get("files", {})
        if not isinstance(raw_files, dict) or not raw_files:
            from aegisai.training.errors import ArtifactChecksumMismatchError

            raise ArtifactChecksumMismatchError(
                f"manifest.json at {storage_uri!r} has empty or invalid files section.",
                details={"storage_uri": storage_uri},
            )

        try:
            file_meta_map = {
                k: CheckpointFileMetadata(sha256=v["sha256"], size_bytes=v["size_bytes"])
                for k, v in raw_files.items()
            }
        except (KeyError, TypeError, ValueError) as exc:
            from aegisai.training.errors import ArtifactChecksumMismatchError

            raise ArtifactChecksumMismatchError(
                f"manifest.json at {storage_uri!r} contains invalid file metadata.",
                details={"storage_uri": storage_uri},
                cause=exc,
            ) from exc

        derived_checksum = compute_manifest_checksum(file_meta_map)
        if declared_manifest_checksum and derived_checksum != declared_manifest_checksum:
            from aegisai.training.errors import ArtifactChecksumMismatchError

            raise ArtifactChecksumMismatchError(
                f"Derived manifest checksum {derived_checksum!r} does not match "
                f"declared manifest_checksum {declared_manifest_checksum!r}.",
                details={"storage_uri": storage_uri},
            )

        # Detect undeclared / rogue files in artifact directory
        disk_files = {
            p.relative_to(final_path).as_posix()
            for p in final_path.rglob("*")
            if p.is_file() and p.name != "manifest.json"
        }
        undeclared = disk_files - set(file_meta_map.keys())
        if undeclared:
            from aegisai.training.errors import ArtifactChecksumMismatchError

            raise ArtifactChecksumMismatchError(
                f"Undeclared/rogue files found in artifact directory "
                f"{storage_uri!r}: {undeclared!r}.",
                details={"storage_uri": storage_uri, "undeclared_files": list(undeclared)},
            )

        # Verify every individual file on disk
        for rel_path, meta in file_meta_map.items():
            disk_file = final_path / rel_path
            assert_safe_extension(disk_file)

            if not disk_file.exists():
                from aegisai.training.errors import ArtifactNotFoundError

                raise ArtifactNotFoundError(
                    f"Artifact file {rel_path!r} missing on disk at {storage_uri!r}.",
                    details={"storage_uri": storage_uri, "missing_file": rel_path},
                )

            actual_file_sha = compute_sha256_streaming(disk_file)
            if actual_file_sha != meta.sha256:
                from aegisai.training.errors import ArtifactChecksumMismatchError

                raise ArtifactChecksumMismatchError(
                    f"File {rel_path!r} checksum mismatch: "
                    f"expected={meta.sha256!r}, actual={actual_file_sha!r}.",
                    details={
                        "storage_uri": storage_uri,
                        "file": rel_path,
                        "expected": meta.sha256,
                        "actual": actual_file_sha,
                    },
                )

            if disk_file.suffix.lower() == ".safetensors":
                validate_safetensors_header(disk_file)

        return True

    def delete_publication(self, path: str | Path) -> None:
        """Delete a temporary or orphaned directory (idempotent)."""
        target = Path(path).resolve()
        _assert_inside_root(target, self._root)
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)

    def list_artifacts(self, tenant_id: str, job_id: str) -> list[str]:
        """Return absolute path strings for all published artifacts in a job."""
        base = self._tenant_job_dir(tenant_id, job_id)
        if not base.exists():
            return []

        results: list[str] = []
        for child in base.iterdir():
            # Skip temporary staging directories
            if child.name.startswith(_TMP_PREFIX):
                continue
            if child.is_dir() and (child / "manifest.json").exists():
                results.append(str(child))
        return sorted(results)

    @property
    def root(self) -> Path:
        """Return the configured artifact root directory."""
        return self._root
