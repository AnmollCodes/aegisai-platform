"""
AegisAI — SQLAlchemy ORM Models (Foundation Schema)

Design principles:
- Every tenant-owned record has an explicit tenant_id FK
- UUIDs for all primary keys (no sequential integer IDs leaking counts)
- All timestamps stored as TIMESTAMPTZ (timezone-aware)
- No nullable columns without explicit reasoning
- pgvector is imported but only used in Phase 3 models (not here yet)

Phase 0 tables:
  - tenants           — multi-tenancy anchor
  - users             — per-tenant users
  - request_traces    — observability foundation (one row per API request)
  - schema_metadata   — version and configuration bookkeeping
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# ─── Base ─────────────────────────────────────────────────────────────────────


class Base(DeclarativeBase):
    """Base class for all AegisAI ORM models."""

    pass


# ─── Shared mixins ────────────────────────────────────────────────────────────


class TimestampMixin:
    """Mixin: created_at + updated_at columns, set automatically."""

    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
    )


# ─── Tenants ──────────────────────────────────────────────────────────────────


class Tenant(TimestampMixin, Base):
    """An organizational tenant.

    Every enterprise customer maps to one Tenant.
    All other records that belong to a tenant reference this table.
    """

    __tablename__ = "tenants"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=sa.text("gen_random_uuid()"),
    )
    slug: Mapped[str] = mapped_column(
        sa.String(64),
        unique=True,
        nullable=False,
        index=True,
        comment="URL-safe tenant identifier (e.g. 'acme-corp')",
    )
    name: Mapped[str] = mapped_column(
        sa.String(256),
        nullable=False,
        comment="Display name of the tenant organization",
    )
    is_active: Mapped[bool] = mapped_column(
        sa.Boolean,
        nullable=False,
        default=True,
        server_default=sa.true(),
    )

    # Relationships (populated in later phases)
    users: Mapped[list[User]] = relationship("User", back_populates="tenant")

    def __repr__(self) -> str:
        return f"<Tenant slug={self.slug!r}>"


# ─── Users ────────────────────────────────────────────────────────────────────


class User(TimestampMixin, Base):
    """A user within a tenant.

    Users are scoped to a tenant — the same email address can exist
    in multiple tenants (they are different users).
    """

    __tablename__ = "users"
    __table_args__ = (
        sa.UniqueConstraint("tenant_id", "email", name="uq_users_tenant_email"),
        sa.Index("ix_users_tenant_id", "tenant_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=sa.text("gen_random_uuid()"),
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        comment="Tenant this user belongs to",
    )
    email: Mapped[str] = mapped_column(
        sa.String(320),
        nullable=False,
        index=True,
        comment="User email address (unique per tenant)",
    )
    hashed_password: Mapped[str] = mapped_column(
        sa.String(256),
        nullable=False,
        comment="Bcrypt-hashed password — never store plaintext",
    )
    is_active: Mapped[bool] = mapped_column(
        sa.Boolean,
        nullable=False,
        default=True,
        server_default=sa.true(),
    )
    role: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
        default="user",
        server_default=sa.literal("user"),
        comment="Role within the tenant: user | admin | owner",
    )

    # Relationships
    tenant: Mapped[Tenant] = relationship("Tenant", back_populates="users")

    def __repr__(self) -> str:
        return f"<User email={self.email!r} tenant={self.tenant_id}>"


# ─── Request Traces ───────────────────────────────────────────────────────────


class RequestTrace(Base):
    """One row per API request — the observability foundation.

    Populated by middleware. Used for:
    - Request correlation (request_id, trace_id)
    - Latency analysis
    - Error rate monitoring
    - User activity auditing

    In Phase 7 (LLMOps), AI-specific fields (model, tokens, cost) will be
    added to a separate table that references this one.
    """

    __tablename__ = "request_traces"
    __table_args__ = (
        sa.Index("ix_request_traces_tenant_id", "tenant_id"),
        sa.Index("ix_request_traces_created_at", "created_at"),
        sa.Index("ix_request_traces_request_id", "request_id", unique=True),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=sa.text("gen_random_uuid()"),
    )
    request_id: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
        comment="Correlation ID (from X-Request-ID header or generated)",
    )
    trace_id: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
        comment="Distributed trace ID (from X-Trace-ID header, if provided)",
    )
    tenant_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("tenants.id", ondelete="SET NULL"),
        nullable=True,
        comment="Tenant making the request (null for unauthenticated)",
    )
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        comment="User making the request (null for unauthenticated)",
    )
    method: Mapped[str | None] = mapped_column(sa.String(16), nullable=True)
    path: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    status_code: Mapped[int | None] = mapped_column(sa.Integer, nullable=True)
    latency_ms: Mapped[int | None] = mapped_column(sa.Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )

    def __repr__(self) -> str:
        return f"<RequestTrace request_id={self.request_id!r} path={self.path!r}>"


# ─── Schema Metadata ──────────────────────────────────────────────────────────


class SchemaMetadata(Base):
    """Key-value store for system-level metadata.

    Used to record:
    - Schema version information
    - Migration history metadata
    - Platform configuration that must be stored
    - Any bootstrapping data

    This is NOT a general-purpose settings store — it's for system metadata.
    """

    __tablename__ = "schema_metadata"

    key: Mapped[str] = mapped_column(
        sa.String(128),
        primary_key=True,
        comment="Metadata key (e.g. 'schema_version', 'platform_initialized_at')",
    )
    value: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        comment="JSON value for this metadata key",
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
    )

    def __repr__(self) -> str:
        return f"<SchemaMetadata key={self.key!r}>"


# ─── Documents (RAG Knowledge Ingestion) ───────────────────────────────────────


class Document(TimestampMixin, Base):
    """An ingested knowledge document.

    Belongs to a tenant. Acts as the parent container for document chunks.
    Tracks content hashing for deduplication and lifecycle management.
    """

    __tablename__ = "documents"
    __table_args__ = (
        sa.Index("ix_documents_tenant_id", "tenant_id"),
        sa.UniqueConstraint("tenant_id", "content_hash", name="uq_documents_tenant_content_hash"),
        sa.Index("ix_documents_content_hash", "tenant_id", "content_hash"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=sa.text("gen_random_uuid()"),
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        comment="Tenant owning this document",
    )
    title: Mapped[str] = mapped_column(
        sa.String(512),
        nullable=False,
        comment="Document title or filename",
    )
    source_type: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
        default="text",
        server_default=sa.literal("text"),
        comment="Source format: text | markdown | pdf | json",
    )
    content_hash: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
        comment="SHA-256 hash of original document content for deduplication",
    )
    doc_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default=sa.text("'{}'::jsonb"),
        comment="Arbitrary document metadata tags",
    )

    # Relationships
    chunks: Mapped[list[DocumentChunk]] = relationship(
        "DocumentChunk",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="DocumentChunk.chunk_index",
    )

    def __repr__(self) -> str:
        return f"<Document id={self.id} title={self.title!r} tenant={self.tenant_id}>"


# ─── Document Chunks (RAG Vector & Full-Text Store) ───────────────────────────


class DocumentChunk(Base):
    """An individual text chunk embedded for vector and full-text search.

    Belongs to both a Tenant (for partition safety) and a Document (parent container).
    """

    __tablename__ = "document_chunks"
    __table_args__ = (
        sa.Index("ix_document_chunks_tenant_id", "tenant_id"),
        sa.Index("ix_document_chunks_document_id", "document_id"),
        sa.UniqueConstraint("document_id", "chunk_index", name="uq_document_chunk_index"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=sa.text("gen_random_uuid()"),
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        comment="Tenant owning this chunk",
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        comment="Parent document",
    )
    chunk_index: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        comment="Sequential index of this chunk within the document",
    )
    content: Mapped[str] = mapped_column(
        sa.Text,
        nullable=False,
        comment="Cleaned chunk text content",
    )
    token_count: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
        server_default=sa.literal(0),
        comment="Estimated token length of the chunk",
    )
    # Embedding column (vector(384) for bge-small-en-v1.5)
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(384),
        nullable=True,
        comment="Dense embedding vector (384 dimensions)",
    )
    chunk_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default=sa.text("'{}'::jsonb"),
        comment="Chunk-specific metadata (header path, page number, etc.)",
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )

    # Relationships
    document: Mapped[Document] = relationship("Document", back_populates="chunks")

    def __repr__(self) -> str:
        return f"<DocumentChunk id={self.id} doc={self.document_id} idx={self.chunk_index}>"


# ─── Agent Persistence & Audit Schema (Phase 4.5) ──────────────────────────────


class AgentRun(Base):
    """An execution run of an autonomous or tool-augmented agent."""

    __tablename__ = "agent_runs"
    __table_args__ = (
        sa.Index("ix_agent_runs_tenant_status", "tenant_id", "status"),
        sa.Index("ix_agent_runs_tenant_created", "tenant_id", "created_at"),
        sa.Index("ix_agent_runs_status_heartbeat", "status", "heartbeat_at"),
        sa.UniqueConstraint(
            "tenant_id", "idempotency_key", name="uq_agent_runs_tenant_idempotency"
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=sa.text("gen_random_uuid()"),
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="Tenant owning this agent run",
    )
    request_id: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
        index=True,
        comment="HTTP/trace request identifier associated with the launch",
    )
    user_id: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
        comment="User identifier within the tenant",
    )
    user_role: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="member",
        server_default=sa.literal("member"),
        comment="Role of the invoking user for tool authorization",
    )
    task: Mapped[str] = mapped_column(
        sa.Text,
        nullable=False,
        comment="Original user prompt or task specification",
    )
    status: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        index=True,
        comment="Current execution lifecycle status",
    )
    termination_reason: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
        comment="Typed reason for terminal state",
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )
    started_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=True,
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=True,
    )
    final_answer: Mapped[str | None] = mapped_column(
        sa.Text,
        nullable=True,
        comment="Sanitized final response text produced by the agent",
    )
    total_iterations: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
        server_default=sa.literal(0),
    )
    total_tool_calls: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
        server_default=sa.literal(0),
    )
    total_input_tokens: Mapped[int | None] = mapped_column(
        sa.Integer,
        nullable=True,
    )
    total_output_tokens: Mapped[int | None] = mapped_column(
        sa.Integer,
        nullable=True,
    )
    total_tokens: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
        server_default=sa.literal(0),
    )
    total_cost_usd: Mapped[float | None] = mapped_column(
        sa.Float,
        nullable=True,
    )
    cost_known: Mapped[bool] = mapped_column(
        sa.Boolean,
        nullable=False,
        default=True,
        server_default=sa.true(),
    )
    execution_time_ms: Mapped[int | None] = mapped_column(
        sa.Integer,
        nullable=True,
    )
    idempotency_key: Mapped[str | None] = mapped_column(
        sa.String(128),
        nullable=True,
        comment="Optional client-provided idempotency key",
    )
    model_name: Mapped[str | None] = mapped_column(
        sa.String(128),
        nullable=True,
    )
    owner_id: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
        index=True,
        comment="Runtime process/worker owner identifier holding the active lease",
    )
    lease_acquired_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=True,
        comment="Timestamp when the run lease was acquired",
    )
    heartbeat_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=True,
        index=True,
        comment="Timestamp of latest heartbeat renewal",
    )
    lease_timeout_seconds: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=900,
        server_default=sa.literal(900),
        comment="Lease expiration threshold in seconds",
    )

    # Relationships
    steps: Mapped[list[AgentStep]] = relationship(
        "AgentStep",
        back_populates="run",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="AgentStep.sequence_number",
    )
    tool_executions: Mapped[list[ToolExecution]] = relationship(
        "ToolExecution",
        back_populates="run",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return f"<AgentRun id={self.id} status={self.status} tenant={self.tenant_id}>"


class AgentStep(Base):
    """An individual reasoning, model call, or tool execution step in an agent run."""

    __tablename__ = "agent_steps"
    __table_args__ = (
        sa.UniqueConstraint("run_id", "sequence_number", name="uq_agent_steps_run_sequence"),
        sa.Index("ix_agent_steps_tenant_run", "tenant_id", "run_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=sa.text("gen_random_uuid()"),
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("agent_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    sequence_number: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        comment="Monotonic step ordering within the run",
    )
    iteration: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        comment="Model decision cycle index",
    )
    step_type: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        comment="Step category: model_call | tool_execution | transition",
    )
    from_state: Mapped[str | None] = mapped_column(
        sa.String(32),
        nullable=True,
    )
    to_state: Mapped[str | None] = mapped_column(
        sa.String(32),
        nullable=True,
    )
    tool_call_id: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
    )
    tool_name: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
    )
    status: Mapped[str | None] = mapped_column(
        sa.String(32),
        nullable=True,
    )
    latency_ms: Mapped[int | None] = mapped_column(
        sa.Integer,
        nullable=True,
    )
    error_type: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
    )
    args_hash: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
    )
    result_truncated: Mapped[bool | None] = mapped_column(
        sa.Boolean,
        nullable=True,
    )
    tokens_used: Mapped[int | None] = mapped_column(
        sa.Integer,
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )

    # Relationships
    run: Mapped[AgentRun] = relationship("AgentRun", back_populates="steps")

    def __repr__(self) -> str:
        return f"<AgentStep id={self.id} run={self.run_id} seq={self.sequence_number}>"


class ToolExecution(Base):
    """Detailed audit record for a tool execution invocation."""

    __tablename__ = "tool_executions"
    __table_args__ = (
        sa.Index("ix_tool_executions_tenant_run", "tenant_id", "run_id"),
        sa.Index("ix_tool_executions_tool_call_id", "tool_call_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=sa.text("gen_random_uuid()"),
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("agent_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    step_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("agent_steps.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    tool_call_id: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
        index=True,
    )
    tool_name: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    tool_version: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="1.0.0",
        server_default=sa.literal("1.0.0"),
    )
    risk_level: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
    )
    latency_ms: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
        server_default=sa.literal(0),
    )
    args_hash: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
    )
    result_truncated: Mapped[bool] = mapped_column(
        sa.Boolean,
        nullable=False,
        default=False,
        server_default=sa.false(),
    )
    original_result_characters: Mapped[int | None] = mapped_column(
        sa.Integer,
        nullable=True,
    )
    returned_result_characters: Mapped[int | None] = mapped_column(
        sa.Integer,
        nullable=True,
    )
    error_type: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )

    # Relationships
    run: Mapped[AgentRun] = relationship("AgentRun", back_populates="tool_executions")

    def __repr__(self) -> str:
        return f"<ToolExecution id={self.id} tool={self.tool_name} status={self.status}>"


# ─── LLMOps Models (Phase 7) ──────────────────────────────────────────────────


class LLMOpsSpanModel(Base):
    """Persisted timed operational span in the llmops schema."""

    __tablename__ = "spans"
    __table_args__ = {"schema": "llmops"}

    span_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    start_time: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        primary_key=True,
        nullable=False,
    )
    trace_id: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
        index=True,
    )
    parent_span_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        nullable=True,
    )
    request_id: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
        index=True,
    )
    run_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        nullable=True,
        index=True,
    )
    tenant_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        nullable=True,
        index=True,
    )
    span_name: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
    )
    span_type: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
        index=True,
    )
    end_time: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
    )
    duration_ms: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    status: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="ok",
    )
    error_code: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
    )
    requested_model: Mapped[str | None] = mapped_column(
        sa.String(128),
        nullable=True,
    )
    actual_model: Mapped[str | None] = mapped_column(
        sa.String(128),
        nullable=True,
    )
    provider: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
    )
    provider_route: Mapped[str | None] = mapped_column(
        sa.String(128),
        nullable=True,
    )
    fallback_used: Mapped[bool] = mapped_column(
        sa.Boolean,
        nullable=False,
        default=False,
    )
    prompt_tokens: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    completion_tokens: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    total_tokens: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    cost_usd: Mapped[float | None] = mapped_column(
        sa.Float,
        nullable=True,
    )
    attributes: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
    )

    def __repr__(self) -> str:
        return f"<LLMOpsSpan id={self.span_id} type={self.span_type} status={self.status}>"


class LLMOpsEventModel(Base):
    """Persisted point-in-time telemetry event in the llmops schema."""

    __tablename__ = "events"
    __table_args__ = {"schema": "llmops"}

    event_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    trace_id: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
        index=True,
    )
    request_id: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
        index=True,
    )
    run_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        nullable=True,
        index=True,
    )
    tenant_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        nullable=True,
        index=True,
    )
    event_type: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
        index=True,
    )
    classification: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="debug",
    )
    timestamp: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        index=True,
        server_default=sa.func.now(),
    )
    attributes: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
    )

    def __repr__(self) -> str:
        return (
            f"<LLMOpsEvent id={self.event_id} type={self.event_type} class={self.classification}>"
        )


# ─── LLMOps Registries ─────────────────────────────────────────────────────────


class LLMOpsModelRegistryModel(Base):
    """Model registry cataloging LLM configurations, versions, capabilities, and pricing."""

    __tablename__ = "model_registry"
    __table_args__ = (
        sa.Index(
            "uq_active_model_version",
            "model_id",
            unique=True,
            postgresql_where=sa.text("status = 'ACTIVE'"),
        ),
        {"schema": "llmops"},
    )

    model_id: Mapped[str] = mapped_column(
        sa.String(128),
        primary_key=True,
    )
    version: Mapped[str] = mapped_column(
        sa.String(32),
        primary_key=True,
    )
    provider_name: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    requested_model: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
    )
    actual_serving_model: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
    )
    display_name: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
    )
    context_window: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=8192,
    )
    capabilities: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
    )
    pricing_prompt_per_1m: Mapped[float | None] = mapped_column(
        sa.Numeric(10, 4),
        nullable=True,
    )
    pricing_completion_per_1m: Mapped[float | None] = mapped_column(
        sa.Numeric(10, 4),
        nullable=True,
    )
    pricing_known: Mapped[bool] = mapped_column(
        sa.Boolean,
        nullable=False,
        default=True,
    )
    fallback_role: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="NONE",
    )
    fallback_model_id: Mapped[str | None] = mapped_column(
        sa.String(128),
        nullable=True,
    )
    availability_status: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="AVAILABLE",
    )
    status: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="DRAFT",
    )
    checksum: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    previous_active_version: Mapped[str | None] = mapped_column(
        sa.String(32),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
    )
    activated_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=True,
    )
    approved_by: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
    )
    retired_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=True,
    )


class LLMOpsPromptRegistryModel(Base):
    """Prompt registry cataloging prompt templates, scopes, versions, and checksums."""

    __tablename__ = "prompt_registry"
    __table_args__ = (
        sa.Index(
            "uq_active_prompt_global",
            "prompt_id",
            unique=True,
            postgresql_where=sa.text("status = 'ACTIVE' AND tenant_id IS NULL"),
        ),
        sa.Index(
            "uq_active_prompt_tenant",
            "prompt_id",
            "tenant_id",
            unique=True,
            postgresql_where=sa.text("status = 'ACTIVE' AND tenant_id IS NOT NULL"),
        ),
        {"schema": "llmops"},
    )

    prompt_id: Mapped[str] = mapped_column(
        sa.String(64),
        primary_key=True,
    )
    version: Mapped[str] = mapped_column(
        sa.String(32),
        primary_key=True,
    )
    scope: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="GLOBAL",
    )
    tenant_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    system_template: Mapped[str] = mapped_column(
        sa.Text,
        nullable=False,
        default="",
    )
    user_template: Mapped[str] = mapped_column(
        sa.Text,
        nullable=False,
        default="",
    )
    parameters: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
    )
    checksum: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="DRAFT",
    )
    previous_active_version: Mapped[str | None] = mapped_column(
        sa.String(32),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
    )
    activated_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=True,
    )
    approved_by: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
    )
    retired_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=True,
    )


class LLMOpsRetrievalRegistryModel(Base):
    """RAG configuration registry cataloging embedding models, chunking, and RRF settings."""

    __tablename__ = "retrieval_registry"
    __table_args__ = (
        sa.Index(
            "uq_active_retrieval_global",
            "config_id",
            unique=True,
            postgresql_where=sa.text("status = 'ACTIVE' AND tenant_id IS NULL"),
        ),
        sa.Index(
            "uq_active_retrieval_tenant",
            "config_id",
            "tenant_id",
            unique=True,
            postgresql_where=sa.text("status = 'ACTIVE' AND tenant_id IS NOT NULL"),
        ),
        {"schema": "llmops"},
    )

    config_id: Mapped[str] = mapped_column(
        sa.String(64),
        primary_key=True,
    )
    version: Mapped[str] = mapped_column(
        sa.String(32),
        primary_key=True,
    )
    scope: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="GLOBAL",
    )
    tenant_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    embedding_model: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
    )
    embedding_dimension: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
    )
    vector_store: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
        default="pgvector",
    )
    retrieval_mode: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
        default="HYBRID",
    )
    chunk_size: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=512,
    )
    chunk_overlap: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=64,
    )
    top_k: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=5,
    )
    rrf_k: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=60,
    )
    rrf_weight_dense: Mapped[float] = mapped_column(
        sa.Numeric(5, 4),
        nullable=False,
        default=0.5000,
    )
    rrf_weight_sparse: Mapped[float] = mapped_column(
        sa.Numeric(5, 4),
        nullable=False,
        default=0.5000,
    )
    reranker_model: Mapped[str | None] = mapped_column(
        sa.String(128),
        nullable=True,
    )
    parameters: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
    )
    checksum: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="DRAFT",
    )
    previous_active_version: Mapped[str | None] = mapped_column(
        sa.String(32),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
    )
    activated_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=True,
    )
    approved_by: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
    )
    retired_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=True,
    )


class LLMOpsGuardrailRegistryModel(Base):
    """Guardrail policy registry cataloging security rules, rollout modes, and versions."""

    __tablename__ = "guardrail_registry"
    __table_args__ = (
        sa.Index(
            "uq_active_guardrail_global",
            "policy_id",
            unique=True,
            postgresql_where=sa.text("status = 'ACTIVE' AND tenant_id IS NULL"),
        ),
        sa.Index(
            "uq_active_guardrail_tenant",
            "policy_id",
            "tenant_id",
            unique=True,
            postgresql_where=sa.text("status = 'ACTIVE' AND tenant_id IS NOT NULL"),
        ),
        {"schema": "llmops"},
    )

    policy_id: Mapped[str] = mapped_column(
        sa.String(64),
        primary_key=True,
    )
    version: Mapped[str] = mapped_column(
        sa.String(32),
        primary_key=True,
    )
    scope: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="GLOBAL",
    )
    tenant_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    rollout_mode: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="ENFORCE",
    )
    policy_document: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
    )
    rule_count: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    checksum: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="DRAFT",
    )
    previous_active_version: Mapped[str | None] = mapped_column(
        sa.String(32),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
    )
    activated_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=True,
    )
    approved_by: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
    )
    retired_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=True,
    )


class LLMOpsActivationAuditModel(Base):
    """Immutable audit trail for all registry activation and promotion events."""

    __tablename__ = "registry_activation_audits"
    __table_args__ = {"schema": "llmops"}

    audit_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    artifact_type: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
        index=True,
    )
    artifact_id: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
        index=True,
    )
    previous_version: Mapped[str | None] = mapped_column(
        sa.String(32),
        nullable=True,
    )
    new_version: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
    )
    scope: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
    )
    tenant_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        nullable=True,
        index=True,
    )
    actor: Mapped[str | None] = mapped_column(
        sa.String(128),
        nullable=True,
    )
    reason: Mapped[str | None] = mapped_column(
        sa.String(256),
        nullable=True,
    )
    checksum: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    timestamp: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
        index=True,
    )


# ─── Phase 7.3: Experiment & Evaluation Models ───────────────────────────────


class LLMOpsExperimentModel(Base):
    """Experiment definition governing variants, datasets, and gate policies."""

    __tablename__ = "experiments"
    __table_args__ = {"schema": "llmops"}

    experiment_id: Mapped[str] = mapped_column(
        sa.String(128),
        primary_key=True,
    )
    name: Mapped[str] = mapped_column(
        sa.String(256),
        nullable=False,
    )
    description: Mapped[str] = mapped_column(
        sa.Text,
        nullable=False,
        default="",
    )
    owner: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
    )
    scope: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="GLOBAL",
    )
    tenant_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    status: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="DRAFT",
    )
    objective: Mapped[str] = mapped_column(
        sa.Text,
        nullable=False,
        default="",
    )
    dataset_id: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
    )
    dataset_version: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    gate_policy_id: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
    )
    gate_policy_version: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    created_by: Mapped[str | None] = mapped_column(
        sa.String(128),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=True,
    )
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
    )


class LLMOpsExperimentVariantModel(Base):
    """Immutable experiment variant referencing the 7-part artifact identity tuple."""

    __tablename__ = "experiment_variants"
    __table_args__ = (
        sa.UniqueConstraint(
            "experiment_id",
            "role",
            name="uq_experiment_variant_role",
        ),
        {"schema": "llmops"},
    )

    variant_id: Mapped[str] = mapped_column(
        sa.String(128),
        primary_key=True,
    )
    experiment_id: Mapped[str] = mapped_column(
        sa.String(128),
        sa.ForeignKey("llmops.experiments.experiment_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
    )
    requested_model: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
    )
    actual_model: Mapped[str | None] = mapped_column(
        sa.String(128),
        nullable=True,
    )
    provider: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    prompt_version: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    rag_config_version: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    guardrail_policy_version: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    runtime_commit_sha: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    configuration_checksum: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )


class LLMOpsDatasetVersionModel(Base):
    """Immutable evaluation dataset manifest."""

    __tablename__ = "dataset_versions"
    __table_args__ = {"schema": "llmops"}

    dataset_id: Mapped[str] = mapped_column(
        sa.String(128),
        primary_key=True,
    )
    version: Mapped[str] = mapped_column(
        sa.String(64),
        primary_key=True,
    )
    checksum: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    description: Mapped[str] = mapped_column(
        sa.Text,
        nullable=False,
        default="",
    )
    case_count: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    categories: Mapped[list[str]] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
    )
    schema_definition: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )


class LLMOpsEvaluationRunModel(Base):
    """Execution run evaluating an experiment variant against an immutable dataset."""

    __tablename__ = "evaluation_runs"
    __table_args__ = {"schema": "llmops"}

    evaluation_run_id: Mapped[str] = mapped_column(
        sa.String(128),
        primary_key=True,
    )
    experiment_id: Mapped[str] = mapped_column(
        sa.String(128),
        sa.ForeignKey("llmops.experiments.experiment_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    variant_id: Mapped[str] = mapped_column(
        sa.String(128),
        sa.ForeignKey("llmops.experiment_variants.variant_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    dataset_id: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
    )
    dataset_version: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    gate_policy_id: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
    )
    gate_policy_version: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    gate_policy_checksum: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    runtime_commit_sha: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    evaluation_mode: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="DETERMINISTIC",
    )
    status: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="PENDING",
    )
    case_count: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    passed_cases: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    failed_cases: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    skipped_cases: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    started_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=True,
    )
    reproducibility_manifest: Mapped[dict[str, Any] | None] = mapped_column(
        JSONB,
        nullable=True,
    )


class LLMOpsEvaluationCaseResultModel(Base):
    """Per-case evaluation outcome and metric records (secret-safe, no raw prompts)."""

    __tablename__ = "evaluation_case_results"
    __table_args__ = (
        sa.UniqueConstraint(
            "evaluation_run_id",
            "case_id",
            name="uq_eval_run_case_id",
        ),
        {"schema": "llmops"},
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    evaluation_run_id: Mapped[str] = mapped_column(
        sa.String(128),
        sa.ForeignKey("llmops.evaluation_runs.evaluation_run_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    case_id: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
    )
    variant_id: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
    )
    latency_ms: Mapped[float] = mapped_column(
        sa.Float,
        nullable=False,
        default=0.0,
    )
    prompt_tokens: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    completion_tokens: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    total_tokens: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    estimated_cost: Mapped[float | None] = mapped_column(
        sa.Numeric(10, 6),
        nullable=True,
    )
    quality_scores: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
    )
    security_scores: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
    )
    error_code: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
    )
    error_message: Mapped[str | None] = mapped_column(
        sa.Text,
        nullable=True,
    )
    safe_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )


class LLMOpsEvaluationMetricModel(Base):
    """Typed evaluation metric aggregate across an evaluation run."""

    __tablename__ = "evaluation_metrics"
    __table_args__ = (
        sa.UniqueConstraint(
            "evaluation_run_id",
            "metric_name",
            name="uq_eval_run_metric_name",
        ),
        {"schema": "llmops"},
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    evaluation_run_id: Mapped[str] = mapped_column(
        sa.String(128),
        sa.ForeignKey("llmops.evaluation_runs.evaluation_run_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    dimension: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
    )
    metric_name: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    metric_value: Mapped[float] = mapped_column(
        sa.Float,
        nullable=False,
    )
    sample_count: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
    )
    unit: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
    )
    direction: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
    )
    is_valid_sample: Mapped[bool] = mapped_column(
        sa.Boolean,
        nullable=False,
        default=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )


class LLMOpsGateEvaluationModel(Base):
    """Decision record produced by EvaluationGatePolicy evaluation."""

    __tablename__ = "gate_evaluations"
    __table_args__ = {"schema": "llmops"}

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    evaluation_run_id: Mapped[str] = mapped_column(
        sa.String(128),
        sa.ForeignKey("llmops.evaluation_runs.evaluation_run_id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    gate_policy_id: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
    )
    gate_policy_version: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    overall_decision: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
    )
    quality_decision: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
    )
    security_decision: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
    )
    performance_decision: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
    )
    economics_decision: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
    )
    reliability_decision: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
    )
    decision_details: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
    )
    evaluated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )


# ─── LLMOps Analytics Rollups (Phase 7.4) ─────────────────────────────────────


class LLMOpsRollupModel(Base):
    """Persisted time-windowed analytics rollup metric item in the llmops schema."""

    __tablename__ = "rollups"
    __table_args__ = (
        sa.Index(
            "ix_rollups_family_window",
            "granularity",
            "rollup_family",
            "window_start",
        ),
        sa.Index(
            "ix_rollups_window_tenant",
            "granularity",
            "window_start",
            "window_end",
            "tenant_id",
        ),
        sa.Index(
            "ix_rollups_provider_model",
            "provider",
            "requested_model",
            "window_start",
        ),
        sa.Index(
            "ix_rollups_tool_window",
            "tool_name",
            "window_start",
        ),
        {"schema": "llmops"},
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    granularity: Mapped[str] = mapped_column(
        sa.String(16),
        nullable=False,
        index=True,
    )
    window_start: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        index=True,
    )
    window_end: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
    )
    rollup_family: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        index=True,
        default="SYSTEM",
    )
    scope: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="GLOBAL",
    )
    tenant_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    provider: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
        index=True,
    )
    requested_model: Mapped[str | None] = mapped_column(
        sa.String(128),
        nullable=True,
        index=True,
    )
    actual_model: Mapped[str | None] = mapped_column(
        sa.String(128),
        nullable=True,
    )
    span_type: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
        index=True,
    )
    tool_name: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
        index=True,
    )

    # First-class Operational Counters
    sample_count: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    success_count: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    failure_count: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    timeout_count: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    rate_limit_count: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    server_error_count: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    auth_failure_count: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    fallback_count: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )

    # First-class Tokens & Economics
    prompt_tokens: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    completion_tokens: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    total_tokens: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    known_cost_usd: Mapped[float] = mapped_column(
        sa.Float,
        nullable=False,
        default=0.0,
    )
    unknown_cost_count: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    estimated_cost_usd: Mapped[float] = mapped_column(
        sa.Float,
        nullable=False,
        default=0.0,
    )
    actual_reconciled_cost_usd: Mapped[float] = mapped_column(
        sa.Float,
        nullable=False,
        default=0.0,
    )

    # First-class Latency Statistics
    latency_avg_ms: Mapped[float | None] = mapped_column(
        sa.Float,
        nullable=True,
    )
    latency_min_ms: Mapped[float | None] = mapped_column(
        sa.Float,
        nullable=True,
    )
    latency_max_ms: Mapped[float | None] = mapped_column(
        sa.Float,
        nullable=True,
    )
    latency_p50_ms: Mapped[float | None] = mapped_column(
        sa.Float,
        nullable=True,
    )
    latency_p90_ms: Mapped[float | None] = mapped_column(
        sa.Float,
        nullable=True,
    )
    latency_p95_ms: Mapped[float | None] = mapped_column(
        sa.Float,
        nullable=True,
    )
    latency_p99_ms: Mapped[float | None] = mapped_column(
        sa.Float,
        nullable=True,
    )
    is_percentile_sample_valid: Mapped[bool] = mapped_column(
        sa.Boolean,
        nullable=False,
        default=False,
    )

    # Domain Specific Metrics
    guardrail_block_count: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    auth_denied_count: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    retrieved_chunks_sum: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    groundedness_sum: Mapped[float] = mapped_column(
        sa.Float,
        nullable=False,
        default=0.0,
    )
    citation_validity_sum: Mapped[float] = mapped_column(
        sa.Float,
        nullable=False,
        default=0.0,
    )

    # Secondary Extensible Metadata (optional)
    metrics_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
    )

    def __repr__(self) -> str:
        return (
            f"<LLMOpsRollup id={self.id} family={self.rollup_family} gran={self.granularity} "
            f"start={self.window_start} count={self.sample_count}>"
        )


class LLMOpsAlertRuleModel(Base):
    """LLMOps Alert Rule entity in PostgreSQL (Phase 7.6).

    Defines threshold or baseline deviation criteria for operational alerting.
    """

    __tablename__ = "alert_rules"
    __table_args__ = (
        sa.Index("ix_alert_rules_tenant", "tenant_id", "enabled"),
        sa.Index("ix_alert_rules_type", "alert_type", "enabled"),
        {"schema": "llmops"},
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    name: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
    )
    description: Mapped[str] = mapped_column(
        sa.Text,
        nullable=False,
        default="",
    )
    alert_type: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
        index=True,
    )
    severity: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="WARNING",
    )
    scope: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="GLOBAL",
    )
    tenant_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    provider: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
        index=True,
    )
    model: Mapped[str | None] = mapped_column(
        sa.String(128),
        nullable=True,
        index=True,
    )
    metric: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    condition: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
    )
    threshold: Mapped[float | None] = mapped_column(
        sa.Float,
        nullable=True,
    )
    baseline_deviation_pct: Mapped[float | None] = mapped_column(
        sa.Float,
        nullable=True,
    )
    cooldown_seconds: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=3600,
    )
    enabled: Mapped[bool] = mapped_column(
        sa.Boolean,
        nullable=False,
        default=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
    )

    def __repr__(self) -> str:
        return f"<LLMOpsAlertRule id={self.id} name={self.name} type={self.alert_type}>"


class LLMOpsAlertModel(Base):
    """LLMOps Alert Instance entity in PostgreSQL (Phase 7.6).

    Persists operational signals with deterministic deduplication keys and cooldown tracking.
    """

    __tablename__ = "alerts"
    __table_args__ = (
        sa.UniqueConstraint("dedup_key", name="uq_alerts_dedup_key"),
        sa.Index("ix_alerts_status_tenant", "status", "tenant_id", "created_at"),
        sa.Index("ix_alerts_rule_window", "rule_id", "window_id"),
        {"schema": "llmops"},
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    rule_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("llmops.alert_rules.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    dedup_key: Mapped[str] = mapped_column(
        sa.String(255),
        nullable=False,
        unique=True,
        index=True,
    )
    alert_type: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
        index=True,
    )
    severity: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
    )
    scope: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="GLOBAL",
    )
    tenant_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    provider: Mapped[str | None] = mapped_column(
        sa.String(64),
        nullable=True,
        index=True,
    )
    model: Mapped[str | None] = mapped_column(
        sa.String(128),
        nullable=True,
        index=True,
    )
    window_id: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
        index=True,
    )
    current_value: Mapped[float] = mapped_column(
        sa.Float,
        nullable=False,
    )
    baseline_value: Mapped[float | None] = mapped_column(
        sa.Float,
        nullable=True,
    )
    threshold: Mapped[float | None] = mapped_column(
        sa.Float,
        nullable=True,
    )
    deviation: Mapped[float | None] = mapped_column(
        sa.Float,
        nullable=True,
    )
    status: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="OPEN",
        index=True,
    )
    first_seen: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
    )
    last_seen: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
    )
    occurrence_count: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=1,
    )
    cooldown_until: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
    )
    acknowledged_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=True,
    )
    acknowledged_by: Mapped[str | None] = mapped_column(
        sa.String(128),
        nullable=True,
    )
    resolved_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=True,
    )
    resolved_by: Mapped[str | None] = mapped_column(
        sa.String(128),
        nullable=True,
    )
    details_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
    )

    def __repr__(self) -> str:
        return f"<LLMOpsAlert id={self.id} type={self.alert_type} status={self.status}>"


class LLMOpsSLODefinitionModel(Base):
    """LLMOps SLO Definition entity in PostgreSQL (Phase 7.6).

    Configurable service-level objectives for latency, availability, error budgets.
    """

    __tablename__ = "slo_definitions"
    __table_args__ = (
        sa.Index("ix_slo_definitions_tenant", "tenant_id", "enabled"),
        {"schema": "llmops"},
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    name: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
    )
    description: Mapped[str] = mapped_column(
        sa.Text,
        nullable=False,
        default="",
    )
    scope: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="GLOBAL",
    )
    tenant_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    metric: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    target: Mapped[float] = mapped_column(
        sa.Float,
        nullable=False,
    )
    window: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="1h",
    )
    measurement_direction: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="HIGHER_IS_BETTER",
    )
    minimum_sample_count: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=30,
    )
    enabled: Mapped[bool] = mapped_column(
        sa.Boolean,
        nullable=False,
        default=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
    )

    def __repr__(self) -> str:
        return f"<LLMOpsSLODefinition id={self.id} name={self.name} metric={self.metric}>"


class LLMOpsSLOHistoryModel(Base):
    """LLMOps SLO Evaluation Snapshot entity in PostgreSQL (Phase 7.6).

    Historical error-budget accounting and compliance evaluations.
    """

    __tablename__ = "slo_evaluations"
    __table_args__ = (
        sa.UniqueConstraint(
            "slo_id", "window_start", "window_end", name="uq_slo_evaluations_window"
        ),
        sa.Index("ix_slo_evaluations_status", "slo_id", "status"),
        {"schema": "llmops"},
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    slo_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("llmops.slo_definitions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    window_start: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        index=True,
    )
    window_end: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
    )
    observed_value: Mapped[float | None] = mapped_column(
        sa.Float,
        nullable=True,
    )
    target_value: Mapped[float] = mapped_column(
        sa.Float,
        nullable=False,
    )
    sample_count: Mapped[int] = mapped_column(
        sa.Integer,
        nullable=False,
        default=0,
    )
    status: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="HEALTHY",
    )
    allowed_error: Mapped[float | None] = mapped_column(
        sa.Float,
        nullable=True,
    )
    consumed_error_budget: Mapped[float | None] = mapped_column(
        sa.Float,
        nullable=True,
    )
    remaining_error_budget: Mapped[float | None] = mapped_column(
        sa.Float,
        nullable=True,
    )
    is_valid_sample: Mapped[bool] = mapped_column(
        sa.Boolean,
        nullable=False,
        default=False,
    )
    details_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )

    def __repr__(self) -> str:
        return f"<LLMOpsSLOHistory slo={self.slo_id} status={self.status}>"


# ─── Phase 7.7: LLMOps Promotion & Rollback Governance ────────────────────────


class LLMOpsPromotionPolicyModel(Base):
    """LLMOps Promotion Policy entity in PostgreSQL (Phase 7.7).

    Defines governance constraints, approval requirements, and regression thresholds.
    """

    __tablename__ = "promotion_policies"
    __table_args__ = (
        sa.Index("ix_promotion_policies_tenant", "tenant_id", "enabled"),
        sa.Index("ix_promotion_policies_type", "artifact_type", "enabled"),
        {"schema": "llmops"},
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    name: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
    )
    description: Mapped[str] = mapped_column(
        sa.Text,
        nullable=False,
        default="",
    )
    scope: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="GLOBAL",
    )
    tenant_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    artifact_type: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    approval_mode: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="SINGLE_APPROVER",
    )
    require_evaluation: Mapped[bool] = mapped_column(
        sa.Boolean,
        nullable=False,
        default=True,
    )
    require_gate_pass: Mapped[bool] = mapped_column(
        sa.Boolean,
        nullable=False,
        default=True,
    )
    disallow_insufficient_data: Mapped[bool] = mapped_column(
        sa.Boolean,
        nullable=False,
        default=True,
    )
    max_quality_regression_pct: Mapped[float | None] = mapped_column(
        sa.Float,
        nullable=True,
    )
    require_two_person_separation: Mapped[bool] = mapped_column(
        sa.Boolean,
        nullable=False,
        default=False,
    )
    enabled: Mapped[bool] = mapped_column(
        sa.Boolean,
        nullable=False,
        default=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
    )

    def __repr__(self) -> str:
        return f"<LLMOpsPromotionPolicy id={self.id} name={self.name} mode={self.approval_mode}>"


class LLMOpsPromotionRequestModel(Base):
    """LLMOps Promotion Request entity in PostgreSQL (Phase 7.7).

    Captures governed promotion requests, evidence fingerprints, and state progression.
    """

    __tablename__ = "promotion_requests"
    __table_args__ = (
        sa.UniqueConstraint("idempotency_key", name="uq_promotion_requests_idempotency"),
        sa.Index("ix_promotion_requests_status", "status", "tenant_id", "requested_at"),
        sa.Index("ix_promotion_requests_artifact", "artifact_type", "artifact_id"),
        {"schema": "llmops"},
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    policy_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("llmops.promotion_policies.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    artifact_type: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    artifact_id: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
        index=True,
    )
    candidate_version: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    scope: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="GLOBAL",
    )
    tenant_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    evaluation_run_id: Mapped[str | None] = mapped_column(
        sa.String(128),
        sa.ForeignKey("llmops.evaluation_runs.evaluation_run_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    requested_by: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
    )
    reason: Mapped[str] = mapped_column(
        sa.Text,
        nullable=False,
        default="",
    )
    status: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="REQUESTED",
    )
    idempotency_key: Mapped[str | None] = mapped_column(
        sa.String(255),
        nullable=True,
        unique=True,
        index=True,
    )
    evidence_fingerprint: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    details_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
    )
    requested_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
    )

    def __repr__(self) -> str:
        return f"<LLMOpsPromotionRequest id={self.id} status={self.status}>"


class LLMOpsPromotionApprovalModel(Base):
    """LLMOps Promotion Approval Decision entity in PostgreSQL (Phase 7.7).

    Stores individual reviewer decisions for single and dual-approval workflows.
    """

    __tablename__ = "promotion_approvals"
    __table_args__ = (
        sa.UniqueConstraint("promotion_id", "approver_id", name="uq_promotion_approvals_unique"),
        sa.Index("ix_promotion_approvals_promotion", "promotion_id"),
        {"schema": "llmops"},
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    promotion_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("llmops.promotion_requests.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    approver_id: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
    )
    decision: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
    )
    reason: Mapped[str] = mapped_column(
        sa.Text,
        nullable=False,
        default="",
    )
    approved_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )
    details_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
    )

    def __repr__(self) -> str:
        return f"<LLMOpsPromotionApproval promo={self.promotion_id} decision={self.decision}>"


class LLMOpsRollbackRequestModel(Base):
    """LLMOps Rollback Request entity in PostgreSQL (Phase 7.7).

    Tracks restoration of known-good historical immutable artifact versions.
    """

    __tablename__ = "rollback_requests"
    __table_args__ = (
        sa.Index("ix_rollback_requests_artifact", "artifact_type", "artifact_id"),
        sa.Index("ix_rollback_requests_tenant", "tenant_id", "created_at"),
        {"schema": "llmops"},
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    artifact_type: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    artifact_id: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
    )
    current_version: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    target_version: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    scope: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="GLOBAL",
    )
    tenant_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    reason: Mapped[str] = mapped_column(
        sa.Text,
        nullable=False,
        default="",
    )
    requested_by: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
    )
    approved_by: Mapped[str | None] = mapped_column(
        sa.String(128),
        nullable=True,
    )
    status: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="REQUESTED",
    )
    details_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=True,
    )

    def __repr__(self) -> str:
        return f"<LLMOpsRollbackRequest id={self.id} status={self.status}>"


class LLMOpsPromotionAuditEventModel(Base):
    """LLMOps Promotion and Rollback Audit Log entity in PostgreSQL (Phase 7.7).

    Immutable append-only record of all governance lifecycle decisions.
    """

    __tablename__ = "promotion_audit_events"
    __table_args__ = (
        sa.Index("ix_promotion_audit_timestamp", "timestamp"),
        sa.Index("ix_promotion_audit_artifact", "artifact_type", "artifact_id"),
        sa.Index("ix_promotion_audit_promotion", "promotion_id"),
        {"schema": "llmops"},
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    event_type: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    promotion_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("llmops.promotion_requests.id", ondelete="SET NULL"),
        nullable=True,
    )
    rollback_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("llmops.rollback_requests.id", ondelete="SET NULL"),
        nullable=True,
    )
    artifact_type: Mapped[str] = mapped_column(
        sa.String(64),
        nullable=False,
    )
    artifact_id: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
    )
    actor: Mapped[str] = mapped_column(
        sa.String(128),
        nullable=False,
    )
    scope: Mapped[str] = mapped_column(
        sa.String(32),
        nullable=False,
        default="GLOBAL",
    )
    tenant_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        sa.ForeignKey("tenants.id", ondelete="CASCADE"),
        nullable=True,
    )
    decision: Mapped[str | None] = mapped_column(
        sa.String(32),
        nullable=True,
    )
    reason: Mapped[str] = mapped_column(
        sa.Text,
        nullable=False,
        default="",
    )
    details_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
    )
    timestamp: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        nullable=False,
        server_default=sa.func.now(),
    )

    def __repr__(self) -> str:
        return (
            f"<LLMOpsPromotionAuditEvent id={self.id} event={self.event_type} actor={self.actor}>"
        )
