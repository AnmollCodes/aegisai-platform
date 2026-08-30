"""LLMOps Experiments, Variants, Datasets, and Evaluations Schema

Revision ID: 0007_llmops_experiments_and_evaluations
Revises: 0006_llmops_registries_and_telemetry
Create Date: 2026-08-26

Enforces:
- llmops.experiments: Experiment definitions with dataset/gate references and scope
- llmops.experiment_variants: 7-part immutable tuple and checksum identity
- llmops.dataset_versions: Immutable dataset manifests with case counts and SHA-256
- llmops.evaluation_runs: Execution runs tracking variant, dataset, gate, and results
- llmops.evaluation_case_results: Secret-safe per-case results with token/cost/quality metrics
- llmops.evaluation_metrics: Multi-dimensional metrics (Quality, Security, Perf, Cost, Reliability)
- llmops.gate_evaluations: EvaluationGatePolicy decisions (PASS, FAIL, INSUFFICIENT_DATA)
"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID

from alembic import op

# revision identifiers
revision: str = "0007_llmops_experiments_and_evaluations"
down_revision: str | None = "0006_llmops_registries_and_telemetry"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    # 1. llmops.experiments
    op.create_table(
        "experiments",
        sa.Column("experiment_id", sa.String(128), primary_key=True),
        sa.Column("name", sa.String(256), nullable=False),
        sa.Column("description", sa.Text(), nullable=False, server_default=""),
        sa.Column("owner", sa.String(128), nullable=False),
        sa.Column("scope", sa.String(32), nullable=False, server_default="GLOBAL"),
        sa.Column(
            "tenant_id",
            UUID(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=True,
            index=True,
        ),
        sa.Column("status", sa.String(32), nullable=False, server_default="DRAFT"),
        sa.Column("objective", sa.Text(), nullable=False, server_default=""),
        sa.Column("dataset_id", sa.String(128), nullable=False),
        sa.Column("dataset_version", sa.String(64), nullable=False),
        sa.Column("gate_policy_id", sa.String(128), nullable=False),
        sa.Column("gate_policy_version", sa.String(64), nullable=False),
        sa.Column("created_by", sa.String(128), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("metadata_json", JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
        schema="llmops",
    )

    # 2. llmops.experiment_variants
    op.create_table(
        "experiment_variants",
        sa.Column("variant_id", sa.String(128), primary_key=True),
        sa.Column(
            "experiment_id",
            sa.String(128),
            sa.ForeignKey("llmops.experiments.experiment_id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column("role", sa.String(32), nullable=False),
        sa.Column("requested_model", sa.String(128), nullable=False),
        sa.Column("actual_model", sa.String(128), nullable=True),
        sa.Column("provider", sa.String(64), nullable=False),
        sa.Column("prompt_version", sa.String(64), nullable=False),
        sa.Column("rag_config_version", sa.String(64), nullable=False),
        sa.Column("guardrail_policy_version", sa.String(64), nullable=False),
        sa.Column("runtime_commit_sha", sa.String(64), nullable=False),
        sa.Column("configuration_checksum", sa.String(64), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint(
            "experiment_id",
            "role",
            name="uq_experiment_variant_role",
        ),
        schema="llmops",
    )

    # 3. llmops.dataset_versions
    op.create_table(
        "dataset_versions",
        sa.Column("dataset_id", sa.String(128), nullable=False),
        sa.Column("version", sa.String(64), nullable=False),
        sa.Column("checksum", sa.String(64), nullable=False),
        sa.Column("description", sa.Text(), nullable=False, server_default=""),
        sa.Column("case_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("categories", JSONB, nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column(
            "schema_definition",
            JSONB,
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.PrimaryKeyConstraint("dataset_id", "version", name="pk_dataset_versions"),
        schema="llmops",
    )

    # 4. llmops.evaluation_runs
    op.create_table(
        "evaluation_runs",
        sa.Column("evaluation_run_id", sa.String(128), primary_key=True),
        sa.Column(
            "experiment_id",
            sa.String(128),
            sa.ForeignKey("llmops.experiments.experiment_id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column(
            "variant_id",
            sa.String(128),
            sa.ForeignKey("llmops.experiment_variants.variant_id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column("dataset_id", sa.String(128), nullable=False),
        sa.Column("dataset_version", sa.String(64), nullable=False),
        sa.Column("gate_policy_id", sa.String(128), nullable=False),
        sa.Column("gate_policy_version", sa.String(64), nullable=False),
        sa.Column("gate_policy_checksum", sa.String(64), nullable=False),
        sa.Column("runtime_commit_sha", sa.String(64), nullable=False),
        sa.Column(
            "evaluation_mode",
            sa.String(32),
            nullable=False,
            server_default="DETERMINISTIC",
        ),
        sa.Column("status", sa.String(32), nullable=False, server_default="PENDING"),
        sa.Column("case_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("passed_cases", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("failed_cases", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("skipped_cases", sa.Integer(), nullable=False, server_default="0"),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("reproducibility_manifest", JSONB, nullable=True),
        schema="llmops",
    )

    # 5. llmops.evaluation_case_results
    op.create_table(
        "evaluation_case_results",
        sa.Column(
            "id",
            UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column(
            "evaluation_run_id",
            sa.String(128),
            sa.ForeignKey("llmops.evaluation_runs.evaluation_run_id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column("case_id", sa.String(128), nullable=False),
        sa.Column("variant_id", sa.String(128), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("prompt_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("completion_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("total_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("estimated_cost", sa.Numeric(10, 6), nullable=True),
        sa.Column(
            "quality_scores",
            JSONB,
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "security_scores",
            JSONB,
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column("error_code", sa.String(64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "safe_metadata",
            JSONB,
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint(
            "evaluation_run_id",
            "case_id",
            name="uq_eval_run_case_id",
        ),
        schema="llmops",
    )

    # 6. llmops.evaluation_metrics
    op.create_table(
        "evaluation_metrics",
        sa.Column(
            "id",
            UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column(
            "evaluation_run_id",
            sa.String(128),
            sa.ForeignKey("llmops.evaluation_runs.evaluation_run_id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        ),
        sa.Column("dimension", sa.String(32), nullable=False),
        sa.Column("metric_name", sa.String(64), nullable=False),
        sa.Column("metric_value", sa.Float(), nullable=False),
        sa.Column("sample_count", sa.Integer(), nullable=False),
        sa.Column("unit", sa.String(32), nullable=False),
        sa.Column("direction", sa.String(32), nullable=False),
        sa.Column("is_valid_sample", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint(
            "evaluation_run_id",
            "metric_name",
            name="uq_eval_run_metric_name",
        ),
        schema="llmops",
    )

    # 7. llmops.gate_evaluations
    op.create_table(
        "gate_evaluations",
        sa.Column(
            "id",
            UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column(
            "evaluation_run_id",
            sa.String(128),
            sa.ForeignKey("llmops.evaluation_runs.evaluation_run_id", ondelete="CASCADE"),
            nullable=False,
            unique=True,
        ),
        sa.Column("gate_policy_id", sa.String(128), nullable=False),
        sa.Column("gate_policy_version", sa.String(64), nullable=False),
        sa.Column("overall_decision", sa.String(32), nullable=False),
        sa.Column("quality_decision", sa.String(32), nullable=False),
        sa.Column("security_decision", sa.String(32), nullable=False),
        sa.Column("performance_decision", sa.String(32), nullable=False),
        sa.Column("economics_decision", sa.String(32), nullable=False),
        sa.Column("reliability_decision", sa.String(32), nullable=False),
        sa.Column(
            "decision_details",
            JSONB,
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "evaluated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        schema="llmops",
    )


def downgrade() -> None:
    op.drop_table("gate_evaluations", schema="llmops")
    op.drop_table("evaluation_metrics", schema="llmops")
    op.drop_table("evaluation_case_results", schema="llmops")
    op.drop_table("evaluation_runs", schema="llmops")
    op.drop_table("dataset_versions", schema="llmops")
    op.drop_table("experiment_variants", schema="llmops")
    op.drop_table("experiments", schema="llmops")
