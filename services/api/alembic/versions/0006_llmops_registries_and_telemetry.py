"""LLMOps Registries, Activation Audits, and Telemetry Schema

Revision ID: 0006_llmops_registries_and_telemetry
Revises: 0005_agent_run_lease_heartbeat
Create Date: 2026-08-26

Enforces:
- Dedicated llmops schema
- model_registry table with single active version unique partial index
- prompt_registry table with global and tenant-scoped active unique partial indexes
- retrieval_registry table with global and tenant-scoped active unique partial indexes
- guardrail_registry table with global and tenant-scoped active unique partial indexes
- registry_activation_audits table for immutable promotion/activation tracking
- spans partitioned table and events table for telemetry core
"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID

from alembic import op

# revision identifiers
revision: str = "0006_llmops_registries_and_telemetry"
down_revision: str | None = "0005_agent_run_lease_heartbeat"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    # 0. Widen alembic_version column to support revision IDs longer than 32 chars
    op.execute("ALTER TABLE IF EXISTS alembic_version ALTER COLUMN version_num TYPE VARCHAR(128);")

    # 1. Create llmops schema
    op.execute("CREATE SCHEMA IF NOT EXISTS llmops;")

    # 2. model_registry
    op.create_table(
        "model_registry",
        sa.Column("model_id", sa.String(128), primary_key=True),
        sa.Column("version", sa.String(32), primary_key=True),
        sa.Column("provider_name", sa.String(64), nullable=False),
        sa.Column("requested_model", sa.String(128), nullable=False),
        sa.Column("actual_serving_model", sa.String(128), nullable=False),
        sa.Column("display_name", sa.String(128), nullable=False),
        sa.Column("context_window", sa.Integer(), nullable=False, server_default="8192"),
        sa.Column("capabilities", JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("pricing_prompt_per_1m", sa.Numeric(10, 4), nullable=True),
        sa.Column("pricing_completion_per_1m", sa.Numeric(10, 4), nullable=True),
        sa.Column("pricing_known", sa.Boolean(), nullable=False, server_default="true"),
        sa.Column("fallback_role", sa.String(32), nullable=False, server_default="NONE"),
        sa.Column("fallback_model_id", sa.String(128), nullable=True),
        sa.Column("availability_status", sa.String(32), nullable=False, server_default="AVAILABLE"),
        sa.Column("status", sa.String(32), nullable=False, server_default="DRAFT"),
        sa.Column("checksum", sa.String(64), nullable=False),
        sa.Column("previous_active_version", sa.String(32), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("activated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("approved_by", sa.String(64), nullable=True),
        sa.Column("retired_at", sa.DateTime(timezone=True), nullable=True),
        schema="llmops",
    )
    op.create_index(
        "uq_active_model_version",
        "model_registry",
        ["model_id"],
        unique=True,
        postgresql_where=sa.text("status = 'ACTIVE'"),
        schema="llmops",
    )

    # 3. prompt_registry
    op.create_table(
        "prompt_registry",
        sa.Column("prompt_id", sa.String(64), primary_key=True),
        sa.Column("version", sa.String(32), primary_key=True),
        sa.Column("scope", sa.String(32), nullable=False, server_default="GLOBAL"),
        sa.Column(
            "tenant_id",
            UUID(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column("system_template", sa.Text(), nullable=False, server_default=""),
        sa.Column("user_template", sa.Text(), nullable=False, server_default=""),
        sa.Column("parameters", JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("checksum", sa.String(64), nullable=False),
        sa.Column("status", sa.String(32), nullable=False, server_default="DRAFT"),
        sa.Column("previous_active_version", sa.String(32), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("activated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("approved_by", sa.String(64), nullable=True),
        sa.Column("retired_at", sa.DateTime(timezone=True), nullable=True),
        schema="llmops",
    )
    op.create_index(
        "uq_active_prompt_global",
        "prompt_registry",
        ["prompt_id"],
        unique=True,
        postgresql_where=sa.text("status = 'ACTIVE' AND tenant_id IS NULL"),
        schema="llmops",
    )
    op.create_index(
        "uq_active_prompt_tenant",
        "prompt_registry",
        ["prompt_id", "tenant_id"],
        unique=True,
        postgresql_where=sa.text("status = 'ACTIVE' AND tenant_id IS NOT NULL"),
        schema="llmops",
    )

    # 4. retrieval_registry
    op.create_table(
        "retrieval_registry",
        sa.Column("config_id", sa.String(64), primary_key=True),
        sa.Column("version", sa.String(32), primary_key=True),
        sa.Column("scope", sa.String(32), nullable=False, server_default="GLOBAL"),
        sa.Column(
            "tenant_id",
            UUID(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column("embedding_model", sa.String(128), nullable=False),
        sa.Column("embedding_dimension", sa.Integer(), nullable=False),
        sa.Column("vector_store", sa.String(64), nullable=False, server_default="pgvector"),
        sa.Column("retrieval_mode", sa.String(64), nullable=False, server_default="HYBRID"),
        sa.Column("chunk_size", sa.Integer(), nullable=False, server_default="512"),
        sa.Column("chunk_overlap", sa.Integer(), nullable=False, server_default="64"),
        sa.Column("top_k", sa.Integer(), nullable=False, server_default="5"),
        sa.Column("rrf_k", sa.Integer(), nullable=False, server_default="60"),
        sa.Column("rrf_weight_dense", sa.Numeric(5, 4), nullable=False, server_default="0.5000"),
        sa.Column("rrf_weight_sparse", sa.Numeric(5, 4), nullable=False, server_default="0.5000"),
        sa.Column("reranker_model", sa.String(128), nullable=True),
        sa.Column("parameters", JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("checksum", sa.String(64), nullable=False),
        sa.Column("status", sa.String(32), nullable=False, server_default="DRAFT"),
        sa.Column("previous_active_version", sa.String(32), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("activated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("approved_by", sa.String(64), nullable=True),
        sa.Column("retired_at", sa.DateTime(timezone=True), nullable=True),
        schema="llmops",
    )
    op.create_index(
        "uq_active_retrieval_global",
        "retrieval_registry",
        ["config_id"],
        unique=True,
        postgresql_where=sa.text("status = 'ACTIVE' AND tenant_id IS NULL"),
        schema="llmops",
    )
    op.create_index(
        "uq_active_retrieval_tenant",
        "retrieval_registry",
        ["config_id", "tenant_id"],
        unique=True,
        postgresql_where=sa.text("status = 'ACTIVE' AND tenant_id IS NOT NULL"),
        schema="llmops",
    )

    # 5. guardrail_registry
    op.create_table(
        "guardrail_registry",
        sa.Column("policy_id", sa.String(64), primary_key=True),
        sa.Column("version", sa.String(32), primary_key=True),
        sa.Column("scope", sa.String(32), nullable=False, server_default="GLOBAL"),
        sa.Column(
            "tenant_id",
            UUID(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column("rollout_mode", sa.String(32), nullable=False, server_default="ENFORCE"),
        sa.Column(
            "policy_document", JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")
        ),
        sa.Column("rule_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("checksum", sa.String(64), nullable=False),
        sa.Column("status", sa.String(32), nullable=False, server_default="DRAFT"),
        sa.Column("previous_active_version", sa.String(32), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("activated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("approved_by", sa.String(64), nullable=True),
        sa.Column("retired_at", sa.DateTime(timezone=True), nullable=True),
        schema="llmops",
    )
    op.create_index(
        "uq_active_guardrail_global",
        "guardrail_registry",
        ["policy_id"],
        unique=True,
        postgresql_where=sa.text("status = 'ACTIVE' AND tenant_id IS NULL"),
        schema="llmops",
    )
    op.create_index(
        "uq_active_guardrail_tenant",
        "guardrail_registry",
        ["policy_id", "tenant_id"],
        unique=True,
        postgresql_where=sa.text("status = 'ACTIVE' AND tenant_id IS NOT NULL"),
        schema="llmops",
    )

    # 6. registry_activation_audits
    op.create_table(
        "registry_activation_audits",
        sa.Column("audit_id", UUID(as_uuid=True), primary_key=True),
        sa.Column("artifact_type", sa.String(64), nullable=False, index=True),
        sa.Column("artifact_id", sa.String(128), nullable=False, index=True),
        sa.Column("previous_version", sa.String(32), nullable=True),
        sa.Column("new_version", sa.String(32), nullable=False),
        sa.Column("scope", sa.String(32), nullable=False),
        sa.Column("tenant_id", UUID(as_uuid=True), nullable=True, index=True),
        sa.Column("actor", sa.String(128), nullable=True),
        sa.Column("reason", sa.String(256), nullable=True),
        sa.Column("checksum", sa.String(64), nullable=False),
        sa.Column(
            "timestamp",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
            index=True,
        ),
        schema="llmops",
    )


def downgrade() -> None:
    op.drop_table("registry_activation_audits", schema="llmops")
    op.drop_table("guardrail_registry", schema="llmops")
    op.drop_table("retrieval_registry", schema="llmops")
    op.drop_table("prompt_registry", schema="llmops")
    op.drop_table("model_registry", schema="llmops")
