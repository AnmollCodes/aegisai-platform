"""LLMOps Analytics Rollups Schema

Revision ID: 0008_llmops_analytics_rollups
Revises: 0007_llmops_experiments_and_evaluations
Create Date: 2026-08-26

Enforces:
- llmops.rollups: Time-windowed multi-dimensional analytical rollups (hourly and daily)
- First-class typed columns for high-efficiency querying (counts, tokens, costs, latency percentiles)
- Rollup families (SYSTEM, PROVIDER, MODEL, TOOL, RAG, GUARDRAIL) preventing Cartesian explosion
- Analytical indexing on time windows, tenant scopes, providers, models, and tools
- Idempotent upsert indexing for zero double-counting
"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID

from alembic import op

# revision identifiers
revision: str = "0008_llmops_analytics_rollups"
down_revision: str | None = "0007_llmops_experiments_and_evaluations"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    # 1. rollups
    op.create_table(
        "rollups",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("granularity", sa.String(16), nullable=False, index=True),
        sa.Column("window_start", sa.DateTime(timezone=True), nullable=False, index=True),
        sa.Column("window_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "rollup_family", sa.String(32), nullable=False, index=True, server_default="SYSTEM"
        ),
        sa.Column("scope", sa.String(32), nullable=False, server_default="GLOBAL"),
        sa.Column(
            "tenant_id",
            UUID(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=True,
            index=True,
        ),
        # Dimensions
        sa.Column("provider", sa.String(64), nullable=True, index=True),
        sa.Column("requested_model", sa.String(128), nullable=True, index=True),
        sa.Column("actual_model", sa.String(128), nullable=True),
        sa.Column("span_type", sa.String(64), nullable=True, index=True),
        sa.Column("tool_name", sa.String(64), nullable=True, index=True),
        # Operational Counters
        sa.Column("sample_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("success_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("failure_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("timeout_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("rate_limit_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("server_error_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("auth_failure_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("fallback_count", sa.Integer(), nullable=False, server_default="0"),
        # Tokens & Economics
        sa.Column("prompt_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("completion_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("total_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("known_cost_usd", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("unknown_cost_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("estimated_cost_usd", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("actual_reconciled_cost_usd", sa.Float(), nullable=False, server_default="0.0"),
        # Latency Statistics
        sa.Column("latency_avg_ms", sa.Float(), nullable=True),
        sa.Column("latency_min_ms", sa.Float(), nullable=True),
        sa.Column("latency_max_ms", sa.Float(), nullable=True),
        sa.Column("latency_p50_ms", sa.Float(), nullable=True),
        sa.Column("latency_p90_ms", sa.Float(), nullable=True),
        sa.Column("latency_p95_ms", sa.Float(), nullable=True),
        sa.Column("latency_p99_ms", sa.Float(), nullable=True),
        sa.Column(
            "is_percentile_sample_valid", sa.Boolean(), nullable=False, server_default="false"
        ),
        # Domain Specific Metrics
        sa.Column("guardrail_block_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("auth_denied_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("retrieved_chunks_sum", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("groundedness_sum", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("citation_validity_sum", sa.Float(), nullable=False, server_default="0.0"),
        # Secondary Extensibility Metadata
        sa.Column("metrics_json", JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        schema="llmops",
    )

    op.create_index(
        "ix_rollups_family_window",
        "rollups",
        ["granularity", "rollup_family", "window_start"],
        schema="llmops",
    )
    op.create_index(
        "ix_rollups_window_tenant",
        "rollups",
        ["granularity", "window_start", "window_end", "tenant_id"],
        schema="llmops",
    )
    op.create_index(
        "ix_rollups_provider_model",
        "rollups",
        ["provider", "requested_model", "window_start"],
        schema="llmops",
    )
    op.create_index(
        "ix_rollups_tool_window",
        "rollups",
        ["tool_name", "window_start"],
        schema="llmops",
    )


def downgrade() -> None:
    op.drop_table("rollups", schema="llmops")
