"""
AegisAI — RAG API Router

Endpoints for document ingestion, knowledge search, and question answering with citations.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, status

from aegisai.auth.dependencies import get_current_identity
from aegisai.auth.identity import AuthenticatedIdentity
from aegisai.logging import get_logger
from aegisai.rag.pipeline import RAGPipeline
from aegisai.rag.types import (
    IngestDocumentRequest,
    IngestResult,
    RAGQueryRequest,
    RAGResponse,
    RetrievalQuery,
    ScoredChunk,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/rag", tags=["rag"])


def get_rag_pipeline(request: Request) -> RAGPipeline:
    """FastAPI dependency for accessing the application-managed RAG Pipeline.

    Retrieves the RAGPipeline instance initialized during application startup
    and stored on app.state.
    """
    pipeline: RAGPipeline | None = getattr(request.app.state, "rag_pipeline", None)
    if pipeline is None:
        logger.error("rag_pipeline_not_initialized_on_app_state")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG pipeline is not initialized or unavailable.",
        )
    return pipeline


def get_tenant_id(
    identity: Annotated[AuthenticatedIdentity, Depends(get_current_identity)],
) -> str:
    """Extract authenticated tenant ID for multi-tenant isolation."""
    return identity.tenant_id


# ─── Endpoints ────────────────────────────────────────────────────────────────


@router.post(
    "/documents",
    response_model=IngestResult,
    status_code=status.HTTP_201_CREATED,
    summary="Ingest a knowledge document",
    description="Parses, normalizes, chunks, embeds, and stores a document in the vector store.",
)
async def ingest_document(
    request: IngestDocumentRequest,
    tenant_id: Annotated[str, Depends(get_tenant_id)],
    pipeline: Annotated[RAGPipeline, Depends(get_rag_pipeline)],
) -> IngestResult:
    try:
        return await pipeline.ingest_document(tenant_id=tenant_id, request=request)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.post(
    "/search",
    response_model=list[ScoredChunk],
    summary="Search knowledge chunks",
    description="Executes dense/hybrid search and cross-encoder reranking over ingested passages.",
)
async def search_knowledge(
    query: RetrievalQuery,
    tenant_id: Annotated[str, Depends(get_tenant_id)],
    pipeline: Annotated[RAGPipeline, Depends(get_rag_pipeline)],
) -> list[ScoredChunk]:
    return await pipeline.retrieve(tenant_id=tenant_id, query=query)


@router.post(
    "/query",
    response_model=RAGResponse,
    summary="Ask a question with grounded citations",
    description=(
        "Retrieves context, formats versioned prompts, calls Model Gateway, "
        "and returns answer with verified citations."
    ),
)
async def query_knowledge(
    request: RAGQueryRequest,
    tenant_id: Annotated[str, Depends(get_tenant_id)],
    pipeline: Annotated[RAGPipeline, Depends(get_rag_pipeline)],
) -> RAGResponse:
    return await pipeline.query(tenant_id=tenant_id, request=request)


@router.delete(
    "/documents/{document_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete a knowledge document",
    description="Removes a document and all its embedded chunks from the vector store.",
)
async def delete_document(
    document_id: str,
    tenant_id: Annotated[str, Depends(get_tenant_id)],
    pipeline: Annotated[RAGPipeline, Depends(get_rag_pipeline)],
) -> dict[str, Any]:
    deleted = await pipeline.vector_store.delete_document(tenant_id, document_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found for tenant.",
        )
    return {"deleted": True, "document_id": document_id}
