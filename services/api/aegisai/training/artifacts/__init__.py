"""
AegisAI — Phase 8.4 TrainingOps Artifact Store Package

Public API for the artifact storage plane.  Import order matters here:
verifier is a pure-function module with no internal deps; store depends on
verifier; publisher depends on store and verifier; reconciler depends on
repository and store.
"""

from __future__ import annotations

from aegisai.training.artifacts.store import (
    LocalFilesystemArtifactStore,
    TrainingArtifactStore,
)
from aegisai.training.artifacts.verifier import (
    BLOCKED_EXTENSIONS,
    SafeTensorsHeader,
    build_file_manifest,
    compute_manifest_checksum,
    compute_sha256_streaming,
    is_safe_file_extension,
    validate_safetensors_header,
    verify_file_hash,
)

__all__ = [
    # Store
    "TrainingArtifactStore",
    "LocalFilesystemArtifactStore",
    # Verifier
    "BLOCKED_EXTENSIONS",
    "SafeTensorsHeader",
    "build_file_manifest",
    "compute_manifest_checksum",
    "compute_sha256_streaming",
    "is_safe_file_extension",
    "validate_safetensors_header",
    "verify_file_hash",
]
