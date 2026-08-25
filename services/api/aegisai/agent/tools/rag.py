"""
AegisAI — Search Knowledge Tool

Exposes the verified Phase 3.5 RAG subsystem as a governed, read-only Agent Tool.

Invariants:
- Strictly READ_ONLY with zero side effects.
- Scoped strictly to ToolContext.tenant_id.
- Public dependency on RAGPipeline.retrieve() only.
"""

from __future__ import annotations

import time

from pydantic import BaseModel, ConfigDict, Field

from aegisai.agent.contracts import ToolContext, ToolRiskLevel
from aegisai.agent.tool import Tool
from aegisai.rag.pipeline import RAGPipeline
from aegisai.rag.types import RetrievalQuery


class SearchKnowledgeInput(BaseModel):
    """Input query parameters for organizational knowledge retrieval."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        ...,
        min_length=3,
        max_length=500,
        description="Search query string to find organizational policies, specs, or guidelines.",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum number of relevant evidence chunks to return.",
    )


class EvidenceChunk(BaseModel):
    """Structured retrieved evidence chunk."""

    model_config = ConfigDict(extra="forbid")

    document_title: str
    document_id: str
    chunk_index: int
    content: str
    relevance_score: float


class SearchKnowledgeOutput(BaseModel):
    """Structured output containing evidence chunks and retrieval telemetry."""

    model_config = ConfigDict(extra="forbid")

    results_found: int
    chunks: list[EvidenceChunk] = Field(default_factory=list)
    retrieval_latency_ms: int = 0


class SearchKnowledgeTool(Tool):
    """Searches organizational knowledge base using hybrid RRF and reranking."""

    name = "search_knowledge"
    description = (
        "Search organizational knowledge base, compliance policies, architecture standards, "
        "and specifications to retrieve verified factual evidence."
    )
    version = "1.0.0"
    risk_level = ToolRiskLevel.READ_ONLY
    input_schema = SearchKnowledgeInput
    output_schema = SearchKnowledgeOutput
    timeout_seconds = 15.0
    has_side_effects = False

    def __init__(self, rag_pipeline: RAGPipeline) -> None:
        self._rag_pipeline = rag_pipeline

    async def execute(self, arguments: BaseModel, context: ToolContext) -> BaseModel:
        args = SearchKnowledgeInput.model_validate(arguments)

        retrieval_query = RetrievalQuery(
            query=args.query,
            top_k=args.top_k,
            retrieval_mode="hybrid",
        )

        t0 = time.perf_counter()
        # Security invariant: Scoped strictly to trusted context.tenant_id
        scored_chunks = await self._rag_pipeline.retrieve(
            tenant_id=context.tenant_id,
            query=retrieval_query,
        )
        latency_ms = int((time.perf_counter() - t0) * 1000)

        evidence = [
            EvidenceChunk(
                document_title=c.document_title,
                document_id=c.document_id,
                chunk_index=c.chunk_index,
                content=c.content,
                relevance_score=round(c.final_score if c.final_score is not None else 0.0, 4),
            )
            for c in scored_chunks
        ]

        return SearchKnowledgeOutput(
            results_found=len(evidence),
            chunks=evidence,
            retrieval_latency_ms=latency_ms,
        )
