"""Phase 8.4 — TrainingOps Artifact Store schema

Adds three tables to the llmops schema for artifact publication and dual-write
reconciliation. Zero mutations to any existing table from migrations 0001–0011.

Revision ID: 0012_phase8_artifact_store
Down Revision: 0011_phase8_trainingops_control_plane
Create Date: 2026-08-26
"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID

from alembic import op

# Revision identifiers used by Alembic
revision = "0012_phase8_artifact_store"
down_revision = "0011_phase8_trainingops_control_plane"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ── 1. training_checkpoints ───────────────────────────────────────────────
    # Maps to TrainingCheckpoint ORM model.  Tracks the dual-write publication
    # lifecycle for every model checkpoint produced by a training job.
    op.create_table(
        "training_checkpoints",
        sa.Column("checkpoint_id", sa.String(64), primary_key=True, nullable=False),
        sa.Column(
            "job_id",
            sa.String(64),
            sa.ForeignKey(
                "llmops.training_jobs.job_id",
                name="fk_checkpoints_job",
                ondelete="RESTRICT",
            ),
            nullable=False,
        ),
        sa.Column(
            "tenant_id",
            UUID(as_uuid=True),
            sa.ForeignKey(
                "tenants.id",
                name="fk_checkpoints_tenant",
                ondelete="RESTRICT",
            ),
            nullable=False,
        ),
        sa.Column("step", sa.Integer(), nullable=False),
        sa.Column("epoch", sa.Float(), nullable=False),
        sa.Column("training_loss", sa.Float(), nullable=True),
        sa.Column("validation_loss", sa.Float(), nullable=True),
        sa.Column("storage_uri", sa.Text(), nullable=False),
        sa.Column("manifest_sha256", sa.String(64), nullable=False),
        sa.Column("overall_sha256", sa.String(64), nullable=False),
        sa.Column(
            "is_final",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
        sa.Column(
            "status",
            sa.String(32),
            nullable=False,
            server_default="CREATED",
        ),
        sa.Column(
            "artifact_type",
            sa.String(32),
            nullable=False,
            server_default="lora_adapter",
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("verified_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("registered_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "status IN ('CREATED', 'VALIDATING', 'VERIFIED', 'REGISTER_PENDING', "
            "'REGISTERED', 'ORPHANED', 'CORRUPTED', 'RETIRED')",
            name="ck_checkpoint_status",
        ),
        schema="llmops",
    )

    # Composite index: job_id + step (covering reconciler and job-level queries)
    op.create_index(
        "ix_training_checkpoints_job",
        "training_checkpoints",
        ["job_id", "step"],
        schema="llmops",
    )

    # Partial unique index: exactly one final verified/registered checkpoint per job
    op.create_index(
        "uq_training_checkpoints_final",
        "training_checkpoints",
        ["job_id"],
        unique=True,
        postgresql_where=sa.text("is_final = TRUE AND status IN ('VERIFIED', 'REGISTERED')"),
        schema="llmops",
    )

    # ── 2. training_artifact_publications ─────────────────────────────────────
    # Maps to TrainingArtifactPublication ORM model.  One row per publication
    # attempt; the reconciler sweeps REGISTER_PENDING rows older than 15 min.
    op.create_table(
        "training_artifact_publications",
        sa.Column("publication_id", sa.String(64), primary_key=True, nullable=False),
        sa.Column(
            "checkpoint_id",
            sa.String(64),
            sa.ForeignKey(
                "llmops.training_checkpoints.checkpoint_id",
                name="fk_publications_checkpoint",
                ondelete="CASCADE",
            ),
            nullable=False,
        ),
        sa.Column("artifact_id", sa.String(64), nullable=False),
        sa.Column(
            "job_id",
            sa.String(64),
            sa.ForeignKey(
                "llmops.training_jobs.job_id",
                name="fk_publications_job",
                ondelete="RESTRICT",
            ),
            nullable=False,
        ),
        sa.Column(
            "tenant_id",
            UUID(as_uuid=True),
            sa.ForeignKey(
                "tenants.id",
                name="fk_publications_tenant",
                ondelete="RESTRICT",
            ),
            nullable=False,
        ),
        sa.Column("temporary_path", sa.Text(), nullable=False),
        sa.Column("final_storage_uri", sa.Text(), nullable=False),
        sa.Column(
            "status",
            sa.String(32),
            nullable=False,
            server_default="CREATED",
        ),
        sa.Column("checksum", sa.String(64), nullable=False),
        sa.Column(
            "artifact_type",
            sa.String(32),
            nullable=False,
            server_default="lora_adapter",
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("verified_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("reconciled_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("failure_reason", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "status IN ('CREATED', 'VALIDATING', 'VERIFIED', 'REGISTER_PENDING', "
            "'REGISTERED', 'ORPHANED', 'CORRUPTED')",
            name="ck_publication_status",
        ),
        schema="llmops",
    )

    # Index for reconciler polling: scans REGISTER_PENDING ordered by created_at
    op.create_index(
        "ix_artifact_publications_status",
        "training_artifact_publications",
        ["status", "created_at"],
        schema="llmops",
    )

    # Index for checkpoint-level lookups
    op.create_index(
        "ix_artifact_publications_checkpoint",
        "training_artifact_publications",
        ["checkpoint_id"],
        schema="llmops",
    )

    # ── 3. training_artifact_files ────────────────────────────────────────────
    # Maps to TrainingArtifactFile ORM model.  One row per file within the
    # checkpoint directory; stores SHA-256 and SafeTensors header summary.
    op.create_table(
        "training_artifact_files",
        sa.Column("checkpoint_id", sa.String(64), primary_key=True, nullable=False),
        sa.Column("relative_path", sa.String(512), primary_key=True, nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column(
            "is_safetensors",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
        sa.Column("safetensors_header_summary", JSONB(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.ForeignKeyConstraint(
            ["checkpoint_id"],
            ["llmops.training_checkpoints.checkpoint_id"],
            name="fk_artifact_files_checkpoint",
            ondelete="CASCADE",
        ),
        schema="llmops",
    )

    op.create_index(
        "ix_artifact_files_checkpoint",
        "training_artifact_files",
        ["checkpoint_id"],
        schema="llmops",
    )


def downgrade() -> None:
    # Drop in reverse FK dependency order
    op.drop_table("training_artifact_files", schema="llmops")
    op.drop_table("training_artifact_publications", schema="llmops")
    op.drop_table("training_checkpoints", schema="llmops")
