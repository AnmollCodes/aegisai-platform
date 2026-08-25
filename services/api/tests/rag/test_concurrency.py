"""
Concurrency and race condition verification tests.

Verifies:
- Concurrent document ingestion across multiple tasks
- Duplicate ingestion race conditions (simultaneous upload of identical text)
- Simultaneous queries executed in parallel
"""

from __future__ import annotations

import asyncio

import pytest

from aegisai.models.gateway import ModelGateway
from aegisai.models.providers.test_provider import TestProvider
from aegisai.rag.embeddings.test_provider import TestEmbeddingProvider
from aegisai.rag.pipeline import RAGPipeline
from aegisai.rag.types import IngestDocumentRequest, RAGQueryRequest
from aegisai.rag.vectorstore.memory import MemoryVectorStore


@pytest.fixture()
def concurrent_pipeline() -> RAGPipeline:
    test_provider = TestProvider(default_response="Concurrent answer with citation [1].")
    return RAGPipeline(
        vector_store=MemoryVectorStore(),
        embedding_provider=TestEmbeddingProvider(),
        model_gateway=ModelGateway(provider=test_provider),
    )


class TestConcurrency:
    """Test concurrent operations and race conditions."""

    @pytest.mark.asyncio
    async def test_concurrent_document_ingestion(self, concurrent_pipeline: RAGPipeline) -> None:
        async def ingest_single(i: int) -> str:
            req = IngestDocumentRequest(
                title=f"Doc Parallel {i}",
                content=f"Parallel content payload {i} describing operational workflow {i}.",
            )
            res = await concurrent_pipeline.ingest_document("tenant_concurrent", req)
            return res.document_id

        # Ingest 20 documents concurrently
        doc_ids = await asyncio.gather(*[ingest_single(i) for i in range(20)])

        assert len(doc_ids) == 20
        # Verify all 20 document IDs are unique
        assert len(set(doc_ids)) == 20

    @pytest.mark.asyncio
    async def test_concurrent_duplicate_ingestion_race_condition(
        self, concurrent_pipeline: RAGPipeline
    ) -> None:
        identical_content = "Race condition test text: immutable identical content."

        async def ingest_duplicate(i: int) -> tuple[str, bool]:
            req = IngestDocumentRequest(
                title=f"Duplicate Ingest {i}",
                content=identical_content,
            )
            res = await concurrent_pipeline.ingest_document("tenant_concurrent_race", req)
            return res.document_id, res.is_duplicate

        # Fire 10 simultaneous ingestion requests of the exact same document
        results = await asyncio.gather(*[ingest_duplicate(i) for i in range(10)])
        doc_ids = [r[0] for r in results]

        # All results must point to the exact same document ID
        assert len(set(doc_ids)) == 1

    @pytest.mark.asyncio
    async def test_concurrent_rag_queries(self, concurrent_pipeline: RAGPipeline) -> None:
        # Pre-seed document
        await concurrent_pipeline.ingest_document(
            "tenant_query_conc",
            IngestDocumentRequest(
                title="Parallel Search Base",
                content=(
                    "Parallel search operations are evaluated across concurrent worker threads."
                ),
            ),
        )

        async def execute_query(i: int) -> str:
            res = await concurrent_pipeline.query(
                "tenant_query_conc",
                RAGQueryRequest(query=f"Query {i} about parallel search operations"),
            )
            return res.answer

        answers = await asyncio.gather(*[execute_query(i) for i in range(15)])
        assert len(answers) == 15
        for ans in answers:
            assert len(ans) > 0
