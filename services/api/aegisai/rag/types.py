"""
AegisAI — RAG Subsystem Type Definitions

Strongly typed models for document ingestion, chunking, embeddings,
hybrid retrieval, reranking, and citation generation.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field


class IngestDocumentRequest(BaseModel):
    """Payload for ingesting a document into the knowledge base."""

    title: str
    content: str
    source_type: str = "text"  # text | markdown | pdf | json
    metadata: dict[str, Any] = Field(default_factory=dict)
    chunk_size: int = Field(default=512, ge=64, le=4096)
    chunk_overlap: int = Field(default=64, ge=0, le=512)


class ChunkMetadata(BaseModel):
    """Metadata attributes attached to an individual chunk."""

    document_id: str
    document_title: str
    chunk_index: int
    total_chunks: int = 1
    header_path: list[str] = Field(default_factory=list)
    page_number: int | None = None
    source_type: str = "text"
    custom_metadata: dict[str, Any] = Field(default_factory=dict)


class TextChunk(BaseModel):
    """An individual text chunk produced by the chunker."""

    chunk_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    document_id: str = ""
    chunk_index: int = 0
    content: str
    token_count: int = 0
    metadata: ChunkMetadata | None = None
    embedding: list[float] | None = None


class IngestResult(BaseModel):
    """Outcome of document ingestion."""

    document_id: str
    title: str
    content_hash: str
    total_chunks: int
    total_tokens: int
    is_duplicate: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ScoredChunk(BaseModel):
    """A retrieved chunk annotated with relevance scores and ranking metadata."""

    chunk_id: str
    document_id: str
    document_title: str
    chunk_index: int
    content: str
    vector_score: float | None = None
    fts_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    final_score: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalQuery(BaseModel):
    """Query parameters for knowledge retrieval."""

    query: str
    top_k: int = Field(default=5, ge=1, le=50)
    retrieval_mode: str = "hybrid"  # vector | fts | hybrid
    vector_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    fts_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1, le=100)
    filter_metadata: dict[str, Any] | None = None
    enable_reranking: bool = True


class Citation(BaseModel):
    """A grounded citation reference extracted from generated answer."""

    citation_index: int  # 1, 2, 3... corresponding to [1], [2] in text
    chunk_id: str
    document_id: str
    document_title: str
    quote_snippet: str
    relevance_score: float = 0.0


class RAGQueryRequest(BaseModel):
    """Top-level query request for question answering over private knowledge."""

    query: str
    prompt_version: str = "answer_v1"
    retrieval_config: str = "config_v1"
    model: str | None = None  # None = use primary_model
    top_k: int = Field(default=5, ge=1, le=20)
    allow_fallback: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class RAGResponse(BaseModel):
    """Complete RAG response containing answer, citations, and execution telemetry."""

    answer: str
    query: str
    citations: list[Citation] = Field(default_factory=list)
    retrieved_chunks: list[ScoredChunk] = Field(default_factory=list)
    model: str
    actual_model: str
    prompt_version: str
    retrieval_config: str
    tokens_used: int = 0
    cost_usd: float | None = None
    latency_ms: int = 0
    is_grounded: bool = True
    fallback_used: bool = False
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
