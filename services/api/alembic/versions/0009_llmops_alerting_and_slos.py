"""AegisAI — LLMOps Phase 7.6 Alerting, Rules, and SLO Tracking Tables

Revision ID: 0009
Revises: 0008
Create Date: 2026-08-26 12:00:00.000000

Creates:
- llmops.alert_rules (alert definitions, conditions, thresholds, cooldowns)
- llmops.alerts (alert instances, unique deduplication key, lifecycle states)
- llmops.slo_definitions (service-level objective targets, windows, error budgets)
- llmops.slo_evaluations (historical error budget evaluations and status snapshots)
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0009_llmops_alerting_and_slos"
down_revision: str | None = "0008_llmops_analytics_rollups"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # 1. Ensure llmops schema exists
    op.execute("CREATE SCHEMA IF NOT EXISTS llmops;")

    # 2. Create llmops.alert_rules
    op.create_table(
        "alert_rules",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("name", sa.String(128), nullable=False),
        sa.Column("description", sa.Text(), nullable=False, server_default=""),
        sa.Column("alert_type", sa.String(64), nullable=False),
        sa.Column("severity", sa.String(32), nullable=False, server_default="WARNING"),
        sa.Column("scope", sa.String(32), nullable=False, server_default="GLOBAL"),
        sa.Column(
            "tenant_id",
            UUID(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column("provider", sa.String(64), nullable=True),
        sa.Column("model", sa.String(128), nullable=True),
        sa.Column("metric", sa.String(64), nullable=False),
        sa.Column("condition", sa.String(32), nullable=False),
        sa.Column("threshold", sa.Float(), nullable=True),
        sa.Column("baseline_deviation_pct", sa.Float(), nullable=True),
        sa.Column("cooldown_seconds", sa.Integer(), nullable=False, server_default="3600"),
        sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        schema="llmops",
    )
    op.create_index(
        "ix_alert_rules_tenant", "alert_rules", ["tenant_id", "enabled"], schema="llmops"
    )
    op.create_index(
        "ix_alert_rules_type", "alert_rules", ["alert_type", "enabled"], schema="llmops"
    )

    # 3. Create llmops.alerts
    op.create_table(
        "alerts",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "rule_id",
            UUID(as_uuid=True),
            sa.ForeignKey("llmops.alert_rules.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("dedup_key", sa.String(255), nullable=False),
        sa.Column("alert_type", sa.String(64), nullable=False),
        sa.Column("severity", sa.String(32), nullable=False),
        sa.Column("scope", sa.String(32), nullable=False, server_default="GLOBAL"),
        sa.Column(
            "tenant_id",
            UUID(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column("provider", sa.String(64), nullable=True),
        sa.Column("model", sa.String(128), nullable=True),
        sa.Column("window_id", sa.String(64), nullable=False),
        sa.Column("current_value", sa.Float(), nullable=False),
        sa.Column("baseline_value", sa.Float(), nullable=True),
        sa.Column("threshold", sa.Float(), nullable=True),
        sa.Column("deviation", sa.Float(), nullable=True),
        sa.Column("status", sa.String(32), nullable=False, server_default="OPEN"),
        sa.Column("first_seen", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_seen", sa.DateTime(timezone=True), nullable=False),
        sa.Column("occurrence_count", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("cooldown_until", sa.DateTime(timezone=True), nullable=False),
        sa.Column("acknowledged_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("acknowledged_by", sa.String(128), nullable=True),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("resolved_by", sa.String(128), nullable=True),
        sa.Column("details_json", JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.UniqueConstraint("dedup_key", name="uq_alerts_dedup_key"),
        schema="llmops",
    )
    op.create_index(
        "ix_alerts_status_tenant", "alerts", ["status", "tenant_id", "created_at"], schema="llmops"
    )
    op.create_index("ix_alerts_rule_window", "alerts", ["rule_id", "window_id"], schema="llmops")

    # 4. Create llmops.slo_definitions
    op.create_table(
        "slo_definitions",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("name", sa.String(128), nullable=False),
        sa.Column("description", sa.Text(), nullable=False, server_default=""),
        sa.Column("scope", sa.String(32), nullable=False, server_default="GLOBAL"),
        sa.Column(
            "tenant_id",
            UUID(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column("metric", sa.String(64), nullable=False),
        sa.Column("target", sa.Float(), nullable=False),
        sa.Column("window", sa.String(32), nullable=False, server_default="1h"),
        sa.Column(
            "measurement_direction",
            sa.String(32),
            nullable=False,
            server_default="HIGHER_IS_BETTER",
        ),
        sa.Column("minimum_sample_count", sa.Integer(), nullable=False, server_default="30"),
        sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        schema="llmops",
    )
    op.create_index(
        "ix_slo_definitions_tenant", "slo_definitions", ["tenant_id", "enabled"], schema="llmops"
    )

    # 5. Create llmops.slo_evaluations
    op.create_table(
        "slo_evaluations",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "slo_id",
            UUID(as_uuid=True),
            sa.ForeignKey("llmops.slo_definitions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("window_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("window_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column("observed_value", sa.Float(), nullable=True),
        sa.Column("target_value", sa.Float(), nullable=False),
        sa.Column("sample_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("status", sa.String(32), nullable=False, server_default="HEALTHY"),
        sa.Column("allowed_error", sa.Float(), nullable=True),
        sa.Column("consumed_error_budget", sa.Float(), nullable=True),
        sa.Column("remaining_error_budget", sa.Float(), nullable=True),
        sa.Column("is_valid_sample", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("details_json", JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.UniqueConstraint(
            "slo_id", "window_start", "window_end", name="uq_slo_evaluations_window"
        ),
        schema="llmops",
    )
    op.create_index(
        "ix_slo_evaluations_status", "slo_evaluations", ["slo_id", "status"], schema="llmops"
    )


def downgrade() -> None:
    op.drop_table("slo_evaluations", schema="llmops")
    op.drop_table("slo_definitions", schema="llmops")
    op.drop_table("alerts", schema="llmops")
    op.drop_table("alert_rules", schema="llmops")
