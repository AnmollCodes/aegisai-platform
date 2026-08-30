"""
test_orchestrator_recovery.py — Zombie reaper and stale lease reconciliation tests.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from aegisai.training.orchestration import (
    DefaultTrainingOrchestrator,
    TrainingOrchestrationConfig,
    TrainingRecoveryCoordinator,
)
from aegisai.training.service import TrainingService


@pytest.mark.asyncio
async def test_recovery_coordinator_reconciles_stale_leases() -> None:
    """Recovery coordinator finds and reconciles jobs whose heartbeat exceeded lease timeout."""
    mock_service = MagicMock(spec=TrainingService)
    mock_service.reconcile_stale_jobs = AsyncMock(return_value=3)

    mock_store = MagicMock()
    mock_store.reconcile_artifacts = MagicMock(return_value=["/tmp/art_1", "/tmp/art_2"])

    config = TrainingOrchestrationConfig(
        heartbeat_interval_seconds=10.0,
        lease_timeout_seconds=300,
        reconciliation_interval_seconds=60,
    )

    coordinator = TrainingRecoveryCoordinator(
        training_service=mock_service,
        artifact_store=mock_store,
        config=config,
    )

    mock_session = AsyncMock()
    results = await coordinator.run_reconciliation_sweep(mock_session)

    assert results["reconciled_jobs"] == 3
    assert results["orphaned_artifacts_cleaned"] == 2
    mock_service.reconcile_stale_jobs.assert_awaited_once()


@pytest.mark.asyncio
async def test_orchestrator_reconcile_stale_leases_facade() -> None:
    """DefaultTrainingOrchestrator.reconcile_stale_leases delegates to recovery coordinator."""
    mock_service = MagicMock(spec=TrainingService)
    mock_service.reconcile_stale_jobs = AsyncMock(return_value=1)

    orchestrator = DefaultTrainingOrchestrator(training_service=mock_service)
    mock_session = AsyncMock()

    count = await orchestrator.reconcile_stale_leases(mock_session)
    assert count == 1
    mock_service.reconcile_stale_jobs.assert_awaited_once()
