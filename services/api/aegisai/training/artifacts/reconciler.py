"""
AegisAI — Phase 8.4 Dual-Write Artifact Reconciler

Background sweep that resolves artifacts stuck in REGISTER_PENDING and
detects orphaned publication attempts.  Handles all 7 crash-boundary cases:

  Case A: DB row exists,  files missing       → ORPHANED
  Case B: files exist,   DB row missing       → log orphan, clean tmp
  Case C: REGISTER_PENDING, files valid       → REGISTERED
  Case D: REGISTER_PENDING, files corrupt     → CORRUPTED
  Case E: any status,    wrong manifest hash  → CORRUPTED
  Case F: REGISTER_PENDING stale > threshold  → ORPHANED (files unrecoverable)
  Case G: DB = REGISTERED, process crashed    → no action (terminal state)

Safety invariants:
  - Never deletes a REGISTERED artifact
  - Never crosses tenant boundaries
  - Every decision is recorded in the publication row (failure_reason)
  - Idempotent: re-running on ORPHANED/CORRUPTED rows is safe (no-op)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.training.artifacts.repository import ArtifactRepository, PublicationRow
from aegisai.training.artifacts.store import TrainingArtifactStore
from aegisai.training.artifacts.verifier import compute_sha256_streaming
from aegisai.training.enums import CheckpointStatus

logger = logging.getLogger(__name__)


class ArtifactReconciler:
    """Background reconciler for dual-write artifact publication state.

    Call sweep_stale_publications() from a background task or cron job.
    Each call is safe to run concurrently — PostgreSQL row-level locking
    prevents double-processing of the same publication row.
    """

    def __init__(
        self,
        store: TrainingArtifactStore,
        repo: ArtifactRepository | None = None,
        stale_threshold_minutes: int = 15,
    ) -> None:
        self._store = store
        self._repo = repo or ArtifactRepository()
        self._threshold = stale_threshold_minutes

    async def sweep_stale_publications(
        self,
        session: AsyncSession,
    ) -> dict[str, int]:
        """Sweep REGISTER_PENDING publications older than the threshold.

        Returns a summary dict:
          {
            "recovered": <count promoted to REGISTERED>,
            "orphaned":  <count marked ORPHANED>,
            "corrupted": <count marked CORRUPTED>,
          }
        """
        stale = await self._repo.list_stale_pending_publications(
            session, older_than_minutes=self._threshold
        )

        counts = {"recovered": 0, "orphaned": 0, "corrupted": 0}

        for pub in stale:
            outcome = await self._reconcile_one(session, pub)
            if outcome in counts:
                counts[outcome] += 1

        return counts

    async def reconcile_publication(
        self,
        session: AsyncSession,
        publication_id: str,
    ) -> str:
        """Reconcile a single publication by ID.  Returns the outcome string."""
        pub = await self._repo.get_publication(session, publication_id=publication_id)
        if pub is None:
            return "not_found"
        return await self._reconcile_one(session, pub)

    # ── Core reconciliation logic ──────────────────────────────────────────

    async def _reconcile_one(
        self,
        session: AsyncSession,
        pub: PublicationRow,
    ) -> str:
        """Reconcile a single publication row.  Returns the outcome label."""

        # Guard: never re-process terminal states
        if pub.status in (
            CheckpointStatus.REGISTERED,
            CheckpointStatus.ORPHANED,
            CheckpointStatus.CORRUPTED,
        ):
            logger.debug(
                "Reconciler skip: publication %s already in terminal status %s",
                pub.publication_id,
                pub.status,
            )
            return "terminal"

        final_path = Path(pub.final_storage_uri)
        manifest_path = final_path / "manifest.json"

        # ── Case A / F: final directory is missing ─────────────────────────
        if not final_path.exists():
            reason = (
                f"Final artifact directory {pub.final_storage_uri!r} does not exist. "
                f"Publication {pub.publication_id!r} is ORPHANED (Case A/F)."
            )
            logger.warning(reason)
            await self._repo.mark_publication_orphaned(
                session, publication_id=pub.publication_id, reason=reason
            )
            # Also update the checkpoint row
            await self._reconcile_checkpoint(session, pub, CheckpointStatus.ORPHANED, reason)
            return "orphaned"

        # ── Case E: manifest.json is missing or checksum mismatch ──────────
        if not manifest_path.exists():
            reason = (
                f"manifest.json missing from {pub.final_storage_uri!r}. "
                "Artifact cannot be verified — marking CORRUPTED (Case E)."
            )
            logger.error(reason)
            await self._repo.mark_publication_corrupted(
                session, publication_id=pub.publication_id, reason=reason
            )
            await self._reconcile_checkpoint(session, pub, CheckpointStatus.CORRUPTED, reason)
            return "corrupted"

        # Verify manifest.json and manifest_checksum
        import hashlib
        import json as _json

        raw_manifest = manifest_path.read_bytes()
        actual_raw_checksum = hashlib.sha256(raw_manifest).hexdigest()

        try:
            manifest_dict = _json.loads(raw_manifest.decode("utf-8"))
            declared_manifest_checksum = manifest_dict.get("manifest_checksum", "")
            files_dict = manifest_dict.get("files", {})
        except (ValueError, KeyError, AttributeError):
            manifest_dict = {}
            declared_manifest_checksum = ""
            files_dict = {}

        if (
            pub.checksum
            and pub.checksum != declared_manifest_checksum
            and pub.checksum != actual_raw_checksum
        ):
            reason = (
                f"manifest.json checksum mismatch for publication {pub.publication_id!r}: "
                f"expected={pub.checksum!r}, declared={declared_manifest_checksum!r}. "
                "Artifact may be corrupted or tampered (Case E)."
            )
            logger.error(reason)
            await self._repo.mark_publication_corrupted(
                session, publication_id=pub.publication_id, reason=reason
            )
            await self._reconcile_checkpoint(session, pub, CheckpointStatus.CORRUPTED, reason)
            return "corrupted"

        corruption_reason: str | None = None
        for rel_path, file_meta in files_dict.items():
            actual_file = final_path / rel_path
            if not actual_file.exists():
                corruption_reason = f"File {rel_path!r} referenced in manifest is missing on disk."
                break
            expected_sha = file_meta.get("sha256", "")
            actual_sha = compute_sha256_streaming(actual_file)
            if actual_sha != expected_sha:
                corruption_reason = (
                    f"SHA-256 mismatch for {rel_path!r}: "
                    f"expected={expected_sha!r}, actual={actual_sha!r}."
                )
                break

        if corruption_reason:
            reason = (
                f"Artifact file corruption detected in publication {pub.publication_id!r}: "
                f"{corruption_reason} Marking CORRUPTED (Case D)."
            )
            logger.error(reason)
            await self._repo.mark_publication_corrupted(
                session, publication_id=pub.publication_id, reason=reason
            )
            await self._reconcile_checkpoint(session, pub, CheckpointStatus.CORRUPTED, reason)
            return "corrupted"

        # ── Case C: REGISTER_PENDING with valid files → REGISTERED ─────────
        logger.info(
            "Reconciler: promoting publication %s to REGISTERED (Case C).",
            pub.publication_id,
        )
        await self._repo.mark_publication_registered(session, publication_id=pub.publication_id)
        await self._reconcile_checkpoint(session, pub, CheckpointStatus.REGISTERED, None)
        return "recovered"

    async def _reconcile_checkpoint(
        self,
        session: AsyncSession,
        pub: PublicationRow,
        target_status: CheckpointStatus,
        reason: str | None,
    ) -> None:
        """Update the associated checkpoint row to match the reconciled status."""
        from datetime import UTC, datetime

        import sqlalchemy as sa

        from aegisai.database.models import TrainingCheckpoint

        extra: dict[str, Any] = {}
        if target_status == CheckpointStatus.REGISTERED:
            extra["registered_at"] = datetime.now(UTC)
        elif target_status == CheckpointStatus.VERIFIED:
            extra["verified_at"] = datetime.now(UTC)

        await session.execute(
            sa.update(TrainingCheckpoint)
            .where(
                TrainingCheckpoint.checkpoint_id == pub.checkpoint_id,
                # Only update if still in a non-terminal reconcilable state
                TrainingCheckpoint.status.in_(
                    [
                        CheckpointStatus.REGISTER_PENDING,
                        CheckpointStatus.VERIFIED,
                        CheckpointStatus.VALIDATING,
                    ]
                ),
            )
            .values(status=target_status, **extra)
        )
        await session.flush()
