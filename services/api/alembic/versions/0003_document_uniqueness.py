"""Enforce tenant-scoped document content hash uniqueness

Revision ID: 0003_document_uniqueness
Revises: 0002_rag_schema
Create Date: 2026-08-25

Enforces:
- UNIQUE(tenant_id, content_hash) constraint on documents table.
This guarantees at the database storage engine layer that a tenant cannot insert
duplicate documents with identical SHA-256 content hashes, even under concurrent
multi-process/worker race conditions.
"""

from __future__ import annotations

from alembic import op

# revision identifiers
revision: str = "0003_document_uniqueness"
down_revision: str | None = "0002_rag_schema"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    # Add unique constraint across (tenant_id, content_hash)
    op.create_unique_constraint(
        "uq_documents_tenant_content_hash",
        "documents",
        ["tenant_id", "content_hash"],
    )


def downgrade() -> None:
    op.drop_constraint(
        "uq_documents_tenant_content_hash",
        "documents",
        type_="unique",
    )
