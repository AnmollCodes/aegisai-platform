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
