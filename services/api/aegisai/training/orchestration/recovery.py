"""
AegisAI — Phase 8.6 TrainingOps Recovery Coordinator

Coordinates control-plane zombie job reconciliation and artifact store
orphan sweeping without duplicating persistence or CAS logic.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.training.artifacts.store import LocalFilesystemArtifactStore
from aegisai.training.orchestration.config import TrainingOrchestrationConfig
from aegisai.training.service import TrainingService

logger = logging.getLogger(__name__)


class TrainingRecoveryCoordinator:
    """Coordinates stale lease detection and artifact store reconciliation sweeps."""

    def __init__(
        self,
        training_service: TrainingService,
        artifact_store: LocalFilesystemArtifactStore | None = None,
        config: TrainingOrchestrationConfig | None = None,
    ) -> None:
        self.training_service = training_service
        self.artifact_store = artifact_store
        self.config = config or TrainingOrchestrationConfig()

    async def run_reconciliation_sweep(
        self,
        session: AsyncSession,
        *,
        now: datetime | None = None,
    ) -> dict[str, int]:
        """
        Executes a unified recovery pass across control plane jobs and artifact stores.
        Returns counts of reconciled jobs and cleaned artifact directories.
        """
        now_utc = now or datetime.now(UTC)
        reconciled_jobs = 0
        orphaned_artifacts_cleaned = 0

        # 1. Reconcile stale job leases where heartbeat has expired
        try:
            reconciled_jobs = await self.training_service.reconcile_stale_jobs(
                session,
                now=now_utc,
            )
            if reconciled_jobs > 0:
                logger.warning(
                    "Reconciled %d stale training jobs (lease timeout: %ds)",
                    reconciled_jobs,
                    self.config.lease_timeout_seconds,
                )
        except Exception:
            logger.exception("Error occurred during stale job reconciliation sweep.")
            raise

        # 2. Sweep orphaned temporary artifact directories if store is configured
        if self.artifact_store is not None:
            try:
                # reconcile_artifacts returns list of cleaned paths or count
                if hasattr(self.artifact_store, "reconcile_artifacts"):
                    cleaned = self.artifact_store.reconcile_artifacts(
                        max_age_seconds=self.config.lease_timeout_seconds
                    )
                    orphaned_artifacts_cleaned = (
                        len(cleaned) if isinstance(cleaned, list) else int(cleaned)
                    )
            except Exception:
                logger.exception("Error occurred during artifact store reconciliation sweep.")

        return {
            "reconciled_jobs": reconciled_jobs,
            "orphaned_artifacts_cleaned": orphaned_artifacts_cleaned,
        }
