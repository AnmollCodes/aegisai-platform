"""AegisAI — Phase 8.3 TrainingOps Dataset & Training Job Persistence Tables

Revision ID: 0011_phase8_trainingops_control_plane
Revises: 0010_llmops_promotion_and_rollback
Create Date: 2026-08-26 16:30:00.000000

Creates:
- llmops.training_datasets (dataset parent entities)
- llmops.training_dataset_versions (immutable approved dataset versions & manifests)
- llmops.training_jobs (training jobs, worker lease tokens, epochs, and fencing state)
- llmops.training_job_events (immutable audit log of training job lifecycle events)
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0011_phase8_trainingops_control_plane"
down_revision: str | None = "0010_llmops_promotion_and_rollback"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # 1. Ensure llmops schema exists
    op.execute("CREATE SCHEMA IF NOT EXISTS llmops;")

    # 2. Create llmops.training_datasets
    op.create_table(
        "training_datasets",
        sa.Column("dataset_id", sa.String(64), primary_key=True),
        sa.Column(
            "tenant_id",
            UUID(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("name", sa.String(128), nullable=False),
        sa.Column("description", sa.Text(), nullable=False, server_default=""),
        sa.Column("created_by", sa.String(64), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        schema="llmops",
    )
    op.create_index(
        "ix_training_datasets_tenant",
        "training_datasets",
        ["tenant_id", "created_at"],
        schema="llmops",
    )

    # 3. Create llmops.training_dataset_versions
    op.create_table(
        "training_dataset_versions",
        sa.Column(
            "id",
            UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column(
            "dataset_id",
            sa.String(64),
            sa.ForeignKey("llmops.training_datasets.dataset_id", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column("version", sa.String(32), nullable=False),
        sa.Column(
            "tenant_id",
            UUID(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("format", sa.String(32), nullable=False, server_default="chat_messages"),
        sa.Column("content_identity_sha256", sa.String(64), nullable=False),
        sa.Column("materialization_sha256", sa.String(64), nullable=False),
        sa.Column("manifest_sha256", sa.String(64), nullable=False),
        sa.Column("sample_count", sa.Integer(), nullable=False),
        sa.Column("train_count", sa.Integer(), nullable=False),
        sa.Column("validation_count", sa.Integer(), nullable=False),
        sa.Column("test_count", sa.Integer(), nullable=False),
        sa.Column("storage_uri", sa.Text(), nullable=False),
        sa.Column("status", sa.String(32), nullable=False, server_default="DRAFT"),
        sa.Column("normalization_version", sa.String(32), nullable=False, server_default="v1.0.0"),
        sa.Column("validator_version", sa.String(32), nullable=False, server_default="v1.0.0"),
        sa.Column("dlp_policy_version", sa.String(32), nullable=False, server_default="v1.0.0"),
        sa.Column(
            "contamination_policy_version", sa.String(32), nullable=False, server_default="v1.0.0"
        ),
        sa.Column("validation_summary", JSONB, nullable=False, server_default="{}"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("approved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("retired_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "status IN ('DRAFT', 'VALIDATING', 'APPROVED', 'REJECTED', 'RETIRED')",
            name="ck_dataset_version_status",
        ),
        sa.CheckConstraint("sample_count >= 0", name="ck_dataset_version_sample_count"),
        sa.CheckConstraint("train_count >= 0", name="ck_dataset_version_train_count"),
        sa.CheckConstraint("validation_count >= 0", name="ck_dataset_version_val_count"),
        sa.CheckConstraint("test_count >= 0", name="ck_dataset_version_test_count"),
        schema="llmops",
    )
    op.create_unique_constraint(
        "uq_dataset_versions_dataset_version",
        "training_dataset_versions",
        ["dataset_id", "version"],
        schema="llmops",
    )
    op.create_index(
        "ix_training_dataset_versions_lookup",
        "training_dataset_versions",
        ["tenant_id", "status"],
        schema="llmops",
    )
    op.create_index(
        "ix_training_dataset_versions_content_hash",
        "training_dataset_versions",
        ["tenant_id", "content_identity_sha256"],
        schema="llmops",
    )

    # 4. Create llmops.training_jobs
    op.create_table(
        "training_jobs",
        sa.Column("job_id", sa.String(64), primary_key=True),
        sa.Column(
            "tenant_id",
            UUID(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("job_idempotency_hash", sa.String(64), nullable=False),
        sa.Column("dataset_id", sa.String(64), nullable=False),
        sa.Column("dataset_version", sa.String(32), nullable=False),
        sa.Column("base_model_id", sa.String(128), nullable=False),
        sa.Column("target_model_name", sa.String(128), nullable=False),
        sa.Column("baseline_model_id", sa.String(128), nullable=True),
        sa.Column("configuration_checksum", sa.String(64), nullable=False),
        sa.Column("hyperparameters", JSONB, nullable=False),
        sa.Column("status", sa.String(32), nullable=False, server_default="QUEUED"),
        sa.Column("priority", sa.Integer(), nullable=False, server_default="100"),
        sa.Column(
            "requested_runtime_profile",
            sa.String(64),
            nullable=False,
            server_default="gpu_standard",
        ),
        sa.Column("worker_id", sa.String(64), nullable=True),
        sa.Column("worker_pid", sa.Integer(), nullable=True),
        sa.Column("allocated_gpu_index", sa.Integer(), nullable=True),
        sa.Column("lease_token", UUID(as_uuid=True), nullable=True),
        sa.Column("lease_epoch", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("lease_renewed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("retry_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("max_retries", sa.Integer(), nullable=False, server_default="2"),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("duration_seconds", sa.Integer(), nullable=True),
        sa.Column("cost_usd", sa.Float(), nullable=True),
        sa.Column("cost_status", sa.String(32), nullable=False, server_default="UNPRICED"),
        sa.Column("error_code", sa.String(64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("safe_failure_metadata", JSONB, nullable=False, server_default="{}"),
        sa.Column(
            "reproducibility_level",
            sa.String(64),
            nullable=False,
            server_default="CONFIGURATION_REPRODUCIBLE",
        ),
        sa.Column("runtime_commit_sha", sa.String(64), nullable=False, server_default=""),
        sa.Column("created_by", sa.String(64), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.ForeignKeyConstraint(
            ["dataset_id", "dataset_version"],
            [
                "llmops.training_dataset_versions.dataset_id",
                "llmops.training_dataset_versions.version",
            ],
            name="fk_training_jobs_dataset_version",
            ondelete="RESTRICT",
        ),
        sa.CheckConstraint(
            "status IN ('QUEUED', 'VALIDATING', 'RUNNING', 'EVALUATING', 'COMPLETED', 'FAILED', 'CANCELLED', 'LIMIT_EXCEEDED')",
            name="ck_training_job_status",
        ),
        sa.CheckConstraint(
            "cost_status IN ('UNPRICED', 'ESTIMATED', 'RECONCILED')",
            name="ck_training_job_cost_status",
        ),
        schema="llmops",
    )
    op.create_index(
        "ix_training_jobs_tenant",
        "training_jobs",
        ["tenant_id", "status"],
        schema="llmops",
    )
    op.create_index(
        "ix_training_jobs_queue_poll",
        "training_jobs",
        ["created_at"],
        schema="llmops",
        postgresql_where=sa.text("status = 'QUEUED'"),
    )
    op.create_index(
        "ix_training_jobs_reaper",
        "training_jobs",
        ["lease_renewed_at"],
        schema="llmops",
        postgresql_where=sa.text("status IN ('VALIDATING', 'RUNNING', 'EVALUATING')"),
    )
    op.create_index(
        "uq_tenant_active_job_hash",
        "training_jobs",
        ["tenant_id", "job_idempotency_hash"],
        unique=True,
        schema="llmops",
        postgresql_where=sa.text("status IN ('QUEUED', 'VALIDATING', 'RUNNING', 'EVALUATING')"),
    )

    # 5. Create llmops.training_job_events
    op.create_table(
        "training_job_events",
        sa.Column(
            "id",
            UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column(
            "job_id",
            sa.String(64),
            sa.ForeignKey("llmops.training_jobs.job_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "tenant_id",
            UUID(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("event_type", sa.String(64), nullable=False),
        sa.Column("from_status", sa.String(32), nullable=True),
        sa.Column("to_status", sa.String(32), nullable=True),
        sa.Column("worker_id", sa.String(64), nullable=True),
        sa.Column("lease_epoch", sa.Integer(), nullable=True),
        sa.Column("message", sa.Text(), nullable=False, server_default=""),
        sa.Column("details_json", JSONB, nullable=False, server_default="{}"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        schema="llmops",
    )
    op.create_index(
        "ix_training_job_events_job",
        "training_job_events",
        ["job_id", "created_at"],
        schema="llmops",
    )
    op.create_index(
        "ix_training_job_events_tenant",
        "training_job_events",
        ["tenant_id", "event_type"],
        schema="llmops",
    )


def downgrade() -> None:
    op.drop_table("training_job_events", schema="llmops")
    op.drop_table("training_jobs", schema="llmops")
    op.drop_table("training_dataset_versions", schema="llmops")
    op.drop_table("training_datasets", schema="llmops")
