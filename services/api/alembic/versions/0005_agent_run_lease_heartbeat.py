"""Agent run lease, owner tracking, and heartbeat reconciliation schema

Revision ID: 0005_agent_run_lease_heartbeat
Revises: 0004_agent_persistence_schema
Create Date: 2026-08-25

Enforces:
- owner_id column for active process/worker lease ownership
- lease_acquired_at column for lease acquisition timestamp
- heartbeat_at column for periodic execution heartbeat timestamp
- lease_timeout_seconds column for configurable lease duration
- Index on (status, heartbeat_at) for efficient stale-run reconciliation
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

# revision identifiers
revision: str = "0005_agent_run_lease_heartbeat"
down_revision: str | None = "0004_agent_persistence_schema"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    # 1. Add lease & heartbeat columns to agent_runs
    op.add_column("agent_runs", sa.Column("owner_id", sa.String(64), nullable=True))
    op.add_column(
        "agent_runs",
        sa.Column("lease_acquired_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "agent_runs",
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "agent_runs",
        sa.Column(
            "lease_timeout_seconds",
            sa.Integer(),
            nullable=False,
            server_default=sa.literal(900),
        ),
    )

    # 2. Add indexes
    op.create_index("ix_agent_runs_owner_id", "agent_runs", ["owner_id"])
    op.create_index("ix_agent_runs_heartbeat_at", "agent_runs", ["heartbeat_at"])
    op.create_index(
        "ix_agent_runs_status_heartbeat",
        "agent_runs",
        ["status", "heartbeat_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_agent_runs_status_heartbeat", table_name="agent_runs")
    op.drop_index("ix_agent_runs_heartbeat_at", table_name="agent_runs")
    op.drop_index("ix_agent_runs_owner_id", table_name="agent_runs")
    op.drop_column("agent_runs", "lease_timeout_seconds")
    op.drop_column("agent_runs", "heartbeat_at")
    op.drop_column("agent_runs", "lease_acquired_at")
    op.drop_column("agent_runs", "owner_id")
