"""AegisAI — LLMOps Phase 7.7 Promotion and Rollback Governance Tables

Revision ID: 0010_llmops_promotion_and_rollback
Revises: 0009_llmops_alerting_and_slos
Create Date: 2026-08-26 13:00:00.000000

Creates:
- llmops.promotion_policies (governance rules, dual-approval, regression tolerances)
- llmops.promotion_requests (promotion request records, evidence fingerprints, state progression)
- llmops.promotion_approvals (individual reviewer approval decisions and audit)
- llmops.rollback_requests (restoration of immutable historical artifact versions)
- llmops.promotion_audit_events (immutable append-only audit trail)
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0010_llmops_promotion_and_rollback"
down_revision: str | None = "0009_llmops_alerting_and_slos"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # 1. Ensure llmops schema exists
    op.execute("CREATE SCHEMA IF NOT EXISTS llmops;")

    # 2. Create llmops.promotion_policies
    op.create_table(
        "promotion_policies",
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
        sa.Column("artifact_type", sa.String(64), nullable=False),
        sa.Column("approval_mode", sa.String(32), nullable=False, server_default="SINGLE_APPROVER"),
        sa.Column(
            "require_evaluation", sa.Boolean(), nullable=False, server_default=sa.text("true")
        ),
        sa.Column(
            "require_gate_pass", sa.Boolean(), nullable=False, server_default=sa.text("true")
        ),
        sa.Column(
            "disallow_insufficient_data",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("true"),
        ),
        sa.Column("max_quality_regression_pct", sa.Float(), nullable=True),
        sa.Column(
            "require_two_person_separation",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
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
        "ix_promotion_policies_tenant",
        "promotion_policies",
        ["tenant_id", "enabled"],
        schema="llmops",
    )
    op.create_index(
        "ix_promotion_policies_type",
        "promotion_policies",
        ["artifact_type", "enabled"],
        schema="llmops",
    )

    # 3. Create llmops.promotion_requests
    op.create_table(
        "promotion_requests",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "policy_id",
            UUID(as_uuid=True),
            sa.ForeignKey("llmops.promotion_policies.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("artifact_type", sa.String(64), nullable=False),
        sa.Column("artifact_id", sa.String(128), nullable=False),
        sa.Column("candidate_version", sa.String(64), nullable=False),
        sa.Column("scope", sa.String(32), nullable=False, server_default="GLOBAL"),
        sa.Column(
            "tenant_id",
            UUID(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column(
            "evaluation_run_id",
            sa.String(128),
            sa.ForeignKey("llmops.evaluation_runs.evaluation_run_id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("requested_by", sa.String(128), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False, server_default=""),
        sa.Column("status", sa.String(32), nullable=False, server_default="REQUESTED"),
        sa.Column("idempotency_key", sa.String(255), nullable=True, unique=True),
        sa.Column("evidence_fingerprint", sa.String(64), nullable=False),
        sa.Column("details_json", JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column(
            "requested_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        schema="llmops",
    )
    op.create_index(
        "ix_promotion_requests_status",
        "promotion_requests",
        ["status", "tenant_id", "requested_at"],
        schema="llmops",
    )
    op.create_index(
        "ix_promotion_requests_artifact",
        "promotion_requests",
        ["artifact_type", "artifact_id"],
        schema="llmops",
    )

    # 4. Create llmops.promotion_approvals
    op.create_table(
        "promotion_approvals",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "promotion_id",
            UUID(as_uuid=True),
            sa.ForeignKey("llmops.promotion_requests.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("approver_id", sa.String(128), nullable=False),
        sa.Column("decision", sa.String(32), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False, server_default=""),
        sa.Column(
            "approved_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("details_json", JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.UniqueConstraint("promotion_id", "approver_id", name="uq_promotion_approvals_unique"),
        schema="llmops",
    )
    op.create_index(
        "ix_promotion_approvals_promotion", "promotion_approvals", ["promotion_id"], schema="llmops"
    )

    # 5. Create llmops.rollback_requests
    op.create_table(
        "rollback_requests",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("artifact_type", sa.String(64), nullable=False),
        sa.Column("artifact_id", sa.String(128), nullable=False),
        sa.Column("current_version", sa.String(64), nullable=False),
        sa.Column("target_version", sa.String(64), nullable=False),
        sa.Column("scope", sa.String(32), nullable=False, server_default="GLOBAL"),
        sa.Column(
            "tenant_id",
            UUID(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column("reason", sa.Text(), nullable=False, server_default=""),
        sa.Column("requested_by", sa.String(128), nullable=False),
        sa.Column("approved_by", sa.String(128), nullable=True),
        sa.Column("status", sa.String(32), nullable=False, server_default="REQUESTED"),
        sa.Column("details_json", JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        schema="llmops",
    )
    op.create_index(
        "ix_rollback_requests_artifact",
        "rollback_requests",
        ["artifact_type", "artifact_id"],
        schema="llmops",
    )
    op.create_index(
        "ix_rollback_requests_tenant",
        "rollback_requests",
        ["tenant_id", "created_at"],
        schema="llmops",
    )

    # 6. Create llmops.promotion_audit_events
    op.create_table(
        "promotion_audit_events",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("event_type", sa.String(64), nullable=False),
        sa.Column(
            "promotion_id",
            UUID(as_uuid=True),
            sa.ForeignKey("llmops.promotion_requests.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "rollback_id",
            UUID(as_uuid=True),
            sa.ForeignKey("llmops.rollback_requests.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("artifact_type", sa.String(64), nullable=False),
        sa.Column("artifact_id", sa.String(128), nullable=False),
        sa.Column("actor", sa.String(128), nullable=False),
        sa.Column("scope", sa.String(32), nullable=False, server_default="GLOBAL"),
        sa.Column(
            "tenant_id",
            UUID(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column("decision", sa.String(32), nullable=True),
        sa.Column("reason", sa.Text(), nullable=False, server_default=""),
        sa.Column("details_json", JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column(
            "timestamp", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        schema="llmops",
    )
    op.create_index(
        "ix_promotion_audit_timestamp", "promotion_audit_events", ["timestamp"], schema="llmops"
    )
    op.create_index(
        "ix_promotion_audit_artifact",
        "promotion_audit_events",
        ["artifact_type", "artifact_id"],
        schema="llmops",
    )
    op.create_index(
        "ix_promotion_audit_promotion", "promotion_audit_events", ["promotion_id"], schema="llmops"
    )


def downgrade() -> None:
    op.drop_table("promotion_audit_events", schema="llmops")
    op.drop_table("rollback_requests", schema="llmops")
    op.drop_table("promotion_approvals", schema="llmops")
    op.drop_table("promotion_requests", schema="llmops")
    op.drop_table("promotion_policies", schema="llmops")
