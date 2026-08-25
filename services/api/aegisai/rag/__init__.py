"""AegisAI — RAG Subsystem Package."""

from aegisai.rag.embeddings.base import EmbeddingProvider
from aegisai.rag.embeddings.local import LocalEmbeddingProvider
from aegisai.rag.embeddings.test_provider import TestEmbeddingProvider
from aegisai.rag.ingestion.chunker import TextChunker
from aegisai.rag.ingestion.parser import DocumentParser
from aegisai.rag.pipeline import RAGPipeline
from aegisai.rag.prompts.manager import (
    PromptManager,
    PromptTemplate,
    RetrievalConfig,
    RetrievalConfigManager,
)
from aegisai.rag.reranking.base import Reranker
from aegisai.rag.reranking.cross_encoder import CrossEncoderReranker
from aegisai.rag.reranking.heuristic import HeuristicReranker
from aegisai.rag.reranking.passthrough import PassThroughReranker
from aegisai.rag.types import (
    Citation,
    IngestDocumentRequest,
    IngestResult,
    RAGQueryRequest,
    RAGResponse,
    RetrievalQuery,
    ScoredChunk,
    TextChunk,
)
from aegisai.rag.vectorstore.base import VectorStore
from aegisai.rag.vectorstore.memory import MemoryVectorStore
from aegisai.rag.vectorstore.pgvector import PGVectorStore

__all__ = [
    "Citation",
    "CrossEncoderReranker",
    "DocumentParser",
    "EmbeddingProvider",
    "HeuristicReranker",
    "IngestDocumentRequest",
    "IngestResult",
    "LocalEmbeddingProvider",
    "MemoryVectorStore",
    "PGVectorStore",
    "PassThroughReranker",
    "PromptManager",
    "PromptTemplate",
    "RAGPipeline",
    "RAGQueryRequest",
    "RAGResponse",
    "Reranker",
    "RetrievalConfig",
    "RetrievalConfigManager",
    "RetrievalQuery",
    "ScoredChunk",
    "TestEmbeddingProvider",
    "TextChunk",
    "TextChunker",
    "VectorStore",
]
