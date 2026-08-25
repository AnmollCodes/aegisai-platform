"""
AegisAI — Enterprise RAG Pipeline

Orchestrates the entire end-to-end RAG lifecycle:
Ingest → Clean → Chunk → Embed → Index → Retrieve (Hybrid RRF) → Rerank →
Build Context → Prompt Engine → Model Gateway → Extract Citations → Telemetry
"""

from __future__ import annotations

import time
import uuid

from aegisai.logging import get_logger, request_id_ctx, trace_id_ctx
from aegisai.models.gateway import ModelGateway
from aegisai.models.types import ChatMessage, LLMRequest
from aegisai.rag.citation_verifier import CitationVerifier
from aegisai.rag.embeddings.base import EmbeddingProvider
from aegisai.rag.ingestion.chunker import TextChunker
from aegisai.rag.ingestion.parser import DocumentParser
from aegisai.rag.prompts.manager import PromptManager, RetrievalConfigManager
from aegisai.rag.reranking.base import Reranker
from aegisai.rag.reranking.heuristic import HeuristicReranker
from aegisai.rag.types import (
    Citation,
    IngestDocumentRequest,
    IngestResult,
    RAGQueryRequest,
    RAGResponse,
    RetrievalQuery,
    ScoredChunk,
)
from aegisai.rag.vectorstore.base import VectorStore

logger = get_logger(__name__)


class RAGPipeline:
    """Production RAG orchestration engine."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_provider: EmbeddingProvider,
        model_gateway: ModelGateway,
        reranker: Reranker | None = None,
        prompt_manager: PromptManager | None = None,
        config_manager: RetrievalConfigManager | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider
        self.model_gateway = model_gateway
        # Default to HeuristicReranker (safe offline default for tests and direct
        # pipeline construction). Production always uses the factory which selects
        # the correct reranker based on rag_reranker_provider config.
        self.reranker = reranker or HeuristicReranker()
        self.prompt_manager = prompt_manager or PromptManager()
        self.config_manager = config_manager or RetrievalConfigManager()

    async def close(self) -> None:
        """Release resources held by embedding providers, rerankers, and vector stores."""
        import asyncio

        if hasattr(self.embedding_provider, "close"):
            close_embed = self.embedding_provider.close
            if asyncio.iscoroutinefunction(close_embed):
                await close_embed()
            else:
                close_embed()

        if hasattr(self.reranker, "close"):
            close_rerank = self.reranker.close
            if asyncio.iscoroutinefunction(close_rerank):
                await close_rerank()
            else:
                close_rerank()

        if hasattr(self.model_gateway, "close"):
            await self.model_gateway.close()

    async def ingest_document(
        self,
        tenant_id: str,
        request: IngestDocumentRequest,
    ) -> IngestResult:
        """Parse, clean, chunk, embed, and index a document into the knowledge base."""
        # 1. Parse & clean
        cleaned_text, content_hash, extracted_meta = DocumentParser.parse(
            request.content, source_type=request.source_type
        )
        if not cleaned_text:
            msg = "Document content is empty after cleaning."
            raise ValueError(msg)

        # 2. Deduplication check
        existing_doc_id = await self.vector_store.find_by_content_hash(tenant_id, content_hash)
        if existing_doc_id:
            logger.info(
                "document_ingestion_duplicate_detected",
                tenant_id=tenant_id,
                existing_doc_id=existing_doc_id,
                title=request.title,
            )
            return IngestResult(
                document_id=existing_doc_id,
                title=request.title,
                content_hash=content_hash,
                total_chunks=0,
                total_tokens=0,
                is_duplicate=True,
            )

        # 3. Chunking
        doc_id = str(uuid.uuid4())
        chunker = TextChunker(chunk_size=request.chunk_size, chunk_overlap=request.chunk_overlap)
        merged_meta = {**request.metadata, **extracted_meta}
        chunks = chunker.chunk(
            cleaned_text,
            document_id=doc_id,
            document_title=request.title,
            custom_metadata=merged_meta,
        )

        # 4. Batch Embeddings
        chunk_texts = [c.content for c in chunks]
        embeddings = await self.embedding_provider.embed_documents(chunk_texts)
        for chunk, emb in zip(chunks, embeddings, strict=False):
            chunk.embedding = emb

        # 5. Index into VectorStore
        await self.vector_store.add_document(
            tenant_id=tenant_id,
            document_id=doc_id,
            title=request.title,
            source_type=request.source_type,
            content_hash=content_hash,
            chunks=chunks,
            metadata=merged_meta,
        )

        total_tokens = sum(c.token_count for c in chunks)
        logger.info(
            "document_ingested_successfully",
            tenant_id=tenant_id,
            document_id=doc_id,
            title=request.title,
            chunks_count=len(chunks),
            total_tokens=total_tokens,
        )

        return IngestResult(
            document_id=doc_id,
            title=request.title,
            content_hash=content_hash,
            total_chunks=len(chunks),
            total_tokens=total_tokens,
            is_duplicate=False,
        )

    async def retrieve(
        self,
        tenant_id: str,
        query: RetrievalQuery,
    ) -> list[ScoredChunk]:
        """Perform dense/hybrid retrieval and optional cross-encoder reranking."""
        start_time = time.perf_counter()

        # 1. Generate query embedding
        query_vector = await self.embedding_provider.embed_query(query.query)

        # 2. Execute retrieval on VectorStore
        if query.retrieval_mode == "vector":
            candidates = await self.vector_store.search_vector(
                tenant_id=tenant_id,
                query_vector=query_vector,
                top_k=query.top_k,
                filter_metadata=query.filter_metadata,
            )
        elif query.retrieval_mode == "fts":
            candidates = await self.vector_store.search_fts(
                tenant_id=tenant_id,
                query_text=query.query,
                top_k=query.top_k,
                filter_metadata=query.filter_metadata,
            )
        else:
            # Hybrid search with Reciprocal Rank Fusion
            candidates = await self.vector_store.search_hybrid(
                tenant_id=tenant_id,
                query_text=query.query,
                query_vector=query_vector,
                top_k=query.top_k,
                vector_weight=query.vector_weight,
                fts_weight=query.fts_weight,
                rrf_k=query.rrf_k,
                filter_metadata=query.filter_metadata,
            )

        # 3. Optional Reranking
        if query.enable_reranking and candidates and self.reranker:
            final_chunks = await self.reranker.rerank(query.query, candidates, top_k=query.top_k)
        else:
            final_chunks = candidates[: query.top_k]

        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        logger.info(
            "rag_retrieval_completed",
            tenant_id=tenant_id,
            mode=query.retrieval_mode,
            retrieved_count=len(final_chunks),
            latency_ms=elapsed_ms,
        )

        return final_chunks

    @staticmethod
    def extract_citations(answer: str, chunks: list[ScoredChunk]) -> list[Citation]:
        """Extract verified citations from answer linked to retrieved chunks."""
        report = CitationVerifier.verify(answer, chunks)
        return report.citations

    async def query(
        self,
        tenant_id: str,
        request: RAGQueryRequest,
    ) -> RAGResponse:
        """Execute full RAG generation pipeline with citations and telemetry."""
        start_time = time.perf_counter()
        req_id = request_id_ctx.get("") or request.metadata.get("request_id", "")
        tr_id = trace_id_ctx.get("") or request.metadata.get("trace_id", "")

        # 1. Load versioned prompt and retrieval config
        prompt_tmpl = self.prompt_manager.load_prompt(request.prompt_version)
        retrieval_cfg = self.config_manager.load_config(request.retrieval_config)

        # 2. Retrieve relevant passages
        retrieval_query = RetrievalQuery(
            query=request.query,
            top_k=request.top_k or retrieval_cfg.top_k,
            retrieval_mode=retrieval_cfg.retrieval_mode,
            vector_weight=retrieval_cfg.vector_weight,
            fts_weight=retrieval_cfg.fts_weight,
            rrf_k=retrieval_cfg.rrf_k,
            enable_reranking=retrieval_cfg.enable_reranking,
        )
        retrieved_chunks = await self.retrieve(tenant_id, retrieval_query)

        # 3. Compile context string
        context_str = self.prompt_manager.build_context_string(retrieved_chunks)
        user_message_content = self.prompt_manager.format_user_prompt(
            prompt_tmpl, query=request.query, context=context_str
        )

        # 4. Formulate LLM request
        llm_request = LLMRequest(
            messages=[
                ChatMessage.system(prompt_tmpl.system_prompt),
                ChatMessage.user(user_message_content),
            ],
            model=request.model,
            temperature=prompt_tmpl.temperature,
            top_p=prompt_tmpl.top_p,
            max_tokens=prompt_tmpl.max_tokens,
            allow_fallback=request.allow_fallback,
            metadata={"request_id": req_id, "trace_id": tr_id, "tenant_id": tenant_id},
        )

        # 5. Dispatch to ModelGateway
        llm_response = await self.model_gateway.complete(llm_request)

        # 6. Comprehensive citation verification & claim-grounding audit
        verification = CitationVerifier.verify(llm_response.content, retrieved_chunks)
        citations = verification.citations
        is_grounded = verification.grounding_status in ("grounded", "refusal")

        total_latency_ms = int((time.perf_counter() - start_time) * 1000)

        logger.info(
            "rag_query_completed",
            tenant_id=tenant_id,
            query=request.query[:50],
            model=llm_response.model,
            actual_model=llm_response.actual_model,
            citations_count=len(citations),
            grounding_status=verification.grounding_status,
            mean_overlap=verification.mean_claim_overlap_score,
            tokens=llm_response.usage.total_tokens,
            cost_usd=llm_response.cost.total_cost_usd,
            latency_ms=total_latency_ms,
        )

        return RAGResponse(
            answer=llm_response.content,
            query=request.query,
            citations=citations,
            retrieved_chunks=retrieved_chunks,
            model=llm_response.model,
            actual_model=llm_response.actual_model,
            prompt_version=prompt_tmpl.version,
            retrieval_config=retrieval_cfg.version,
            tokens_used=llm_response.usage.total_tokens,
            cost_usd=llm_response.cost.total_cost_usd,
            latency_ms=total_latency_ms,
            is_grounded=is_grounded,
            fallback_used=llm_response.fallback_used,
        )
