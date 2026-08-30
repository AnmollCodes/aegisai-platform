"""
AegisAI — Phase 8.6 TrainingOps Orchestration Configuration

Defines configuration timing, limits, and filesystem paths for the TrainingOps
orchestration layer, ensuring clear safety margins between worker heartbeats,
zombie reaper sweeps, and lease timeouts.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingOrchestrationConfig:
    """Explicit configuration parameters for TrainingOps orchestration timing and lifecycle."""

    heartbeat_interval_seconds: float = 10.0
    """Frequency at which active workers issue fenced lease renewal heartbeats."""

    lease_timeout_seconds: int = 300
    """Time without a heartbeat before a job is considered abandoned (5 minutes)."""

    reconciliation_interval_seconds: int = 60
    """Frequency of the background zombie reaper sweep."""

    max_claim_batch_size: int = 1
    """Number of jobs a single worker may claim per cycle."""

    staging_base_dir: str = "/tmp/aegisai/training_staging"  # noqa: S108  # nosec B108: Configurable staging directory
    """Base directory for worker-exclusive scratch environments."""

    max_runtime_seconds: int = 3600
    """Default hard wall-clock timeout for a single training job."""

    max_steps_ceiling: int = 10000
    """Maximum allowable training steps per job."""

    max_epochs_ceiling: int = 100
    """Maximum allowable epochs per job."""

    def __post_init__(self) -> None:
        """Validate timing invariants to guarantee safety margins."""
        if self.heartbeat_interval_seconds <= 0:
            raise ValueError("heartbeat_interval_seconds must be positive.")
        if self.lease_timeout_seconds <= 0:
            raise ValueError("lease_timeout_seconds must be positive.")
        if self.reconciliation_interval_seconds <= 0:
            raise ValueError("reconciliation_interval_seconds must be positive.")
        # Guarantee that lease_timeout is at least 3x the heartbeat interval
        if self.lease_timeout_seconds < self.heartbeat_interval_seconds * 3:
            raise ValueError(
                f"lease_timeout_seconds ({self.lease_timeout_seconds}) must be at least "
                f"3x heartbeat_interval_seconds ({self.heartbeat_interval_seconds}) "
                f"to prevent premature zombie reclamation."
            )
