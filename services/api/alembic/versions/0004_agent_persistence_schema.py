"""Agent persistence, step history, and tool execution schema

Revision ID: 0004_agent_persistence_schema
Revises: 0003_document_uniqueness
Create Date: 2026-08-25

Enforces:
- agent_runs table for persistent run lifecycle, tokens, cost, and idempotency
- agent_steps table for sanitized step trajectories and state transitions
- tool_executions table for granular tool audit records
- strict foreign key relations with ON DELETE CASCADE
- UNIQUE(tenant_id, idempotency_key) for run creation deduplication
- UNIQUE(run_id, sequence_number) for monotonic step ordering
"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import UUID

from alembic import op

# revision identifiers
revision: str = "0004_agent_persistence_schema"
down_revision: str | None = "0003_document_uniqueness"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    # ── 1. Create agent_runs table ────────────────────────────────────────────
    op.create_table(
        "agent_runs",
        sa.Column(
            "id",
            UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column(
            "tenant_id",
            UUID(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column("request_id", sa.String(64), nullable=False, index=True),
        sa.Column("user_id", sa.String(64), nullable=True),
        sa.Column("user_role", sa.String(32), nullable=False, server_default=sa.literal("member")),
        sa.Column("task", sa.Text(), nullable=False),
        sa.Column("status", sa.String(32), nullable=False, index=True),
        sa.Column("termination_reason", sa.String(64), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("final_answer", sa.Text(), nullable=True),
        sa.Column("total_iterations", sa.Integer(), nullable=False, server_default=sa.literal(0)),
        sa.Column("total_tool_calls", sa.Integer(), nullable=False, server_default=sa.literal(0)),
        sa.Column("total_input_tokens", sa.Integer(), nullable=True),
        sa.Column("total_output_tokens", sa.Integer(), nullable=True),
        sa.Column("total_tokens", sa.Integer(), nullable=False, server_default=sa.literal(0)),
        sa.Column("total_cost_usd", sa.Float(), nullable=True),
        sa.Column("cost_known", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("execution_time_ms", sa.Integer(), nullable=True),
        sa.Column("idempotency_key", sa.String(128), nullable=True),
        sa.Column("model_name", sa.String(128), nullable=True),
    )
    op.create_index("ix_agent_runs_tenant_status", "agent_runs", ["tenant_id", "status"])
    op.create_index("ix_agent_runs_tenant_created", "agent_runs", ["tenant_id", "created_at"])
    op.create_unique_constraint(
        "uq_agent_runs_tenant_idempotency",
        "agent_runs",
        ["tenant_id", "idempotency_key"],
    )

    # ── 2. Create agent_steps table ───────────────────────────────────────────
    op.create_table(
        "agent_steps",
        sa.Column(
            "id",
            UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column(
            "run_id",
            UUID(as_uuid=True),
            sa.ForeignKey("agent_runs.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column(
            "tenant_id",
            UUID(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column("sequence_number", sa.Integer(), nullable=False),
        sa.Column("iteration", sa.Integer(), nullable=False),
        sa.Column("step_type", sa.String(32), nullable=False),
        sa.Column("from_state", sa.String(32), nullable=True),
        sa.Column("to_state", sa.String(32), nullable=True),
        sa.Column("tool_call_id", sa.String(64), nullable=True),
        sa.Column("tool_name", sa.String(64), nullable=True),
        sa.Column("status", sa.String(32), nullable=True),
        sa.Column("latency_ms", sa.Integer(), nullable=True),
        sa.Column("error_type", sa.String(64), nullable=True),
        sa.Column("args_hash", sa.String(64), nullable=True),
        sa.Column("result_truncated", sa.Boolean(), nullable=True),
        sa.Column("tokens_used", sa.Integer(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_unique_constraint(
        "uq_agent_steps_run_sequence",
        "agent_steps",
        ["run_id", "sequence_number"],
    )
    op.create_index("ix_agent_steps_tenant_run", "agent_steps", ["tenant_id", "run_id"])

    # ── 3. Create tool_executions table ───────────────────────────────────────
    op.create_table(
        "tool_executions",
        sa.Column(
            "id",
            UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column(
            "run_id",
            UUID(as_uuid=True),
            sa.ForeignKey("agent_runs.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column(
            "tenant_id",
            UUID(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column(
            "step_id",
            UUID(as_uuid=True),
            sa.ForeignKey("agent_steps.id", ondelete="SET NULL"),
            nullable=True,
            index=True,
        ),
        sa.Column("tool_call_id", sa.String(64), nullable=False, index=True),
        sa.Column("tool_name", sa.String(64), nullable=False),
        sa.Column(
            "tool_version", sa.String(32), nullable=False, server_default=sa.literal("1.0.0")
        ),
        sa.Column("risk_level", sa.String(32), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("latency_ms", sa.Integer(), nullable=False, server_default=sa.literal(0)),
        sa.Column("args_hash", sa.String(64), nullable=True),
        sa.Column("result_truncated", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("original_result_characters", sa.Integer(), nullable=True),
        sa.Column("returned_result_characters", sa.Integer(), nullable=True),
        sa.Column("error_type", sa.String(64), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index("ix_tool_executions_tenant_run", "tool_executions", ["tenant_id", "run_id"])


def downgrade() -> None:
    op.drop_table("tool_executions")
    op.drop_table("agent_steps")
    op.drop_table("agent_runs")
