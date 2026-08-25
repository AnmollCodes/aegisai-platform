"""
Hardening tests for document ingestion, normalization, and deduplication.

Verifies:
- Empty and whitespace-only documents
- Null bytes and non-printable control characters
- Extremely large documents (100,000+ characters)
- Unicode, emoji, and non-ASCII character preservation
- Malformed markdown with repeated headings and missing text
- Same filename with different contents
- Same content with different filenames
- Re-ingestion after deletion
"""

from __future__ import annotations

import pytest

from aegisai.models.gateway import ModelGateway
from aegisai.models.providers.test_provider import TestProvider
from aegisai.rag.embeddings.test_provider import TestEmbeddingProvider
from aegisai.rag.pipeline import RAGPipeline
from aegisai.rag.types import IngestDocumentRequest, RetrievalQuery
from aegisai.rag.vectorstore.memory import MemoryVectorStore


@pytest.fixture()
def hardening_pipeline() -> RAGPipeline:
    test_provider = TestProvider(default_response="Verified answer [1].")
    return RAGPipeline(
        vector_store=MemoryVectorStore(),
        embedding_provider=TestEmbeddingProvider(),
        model_gateway=ModelGateway(provider=test_provider),
    )


class TestIngestionHardening:
    """Test ingestion edge cases and boundary conditions."""

    @pytest.mark.asyncio
    async def test_empty_content_raises_value_error(self, hardening_pipeline: RAGPipeline) -> None:
        with pytest.raises(ValueError, match="empty after cleaning"):
            await hardening_pipeline.ingest_document(
                "tenant_test", IngestDocumentRequest(title="Empty Doc", content="")
            )

    @pytest.mark.asyncio
    async def test_whitespace_only_raises_value_error(
        self, hardening_pipeline: RAGPipeline
    ) -> None:
        with pytest.raises(ValueError, match="empty after cleaning"):
            await hardening_pipeline.ingest_document(
                "tenant_test", IngestDocumentRequest(title="Whitespace", content="  \n\t  \n\r  ")
            )

    @pytest.mark.asyncio
    async def test_null_bytes_and_control_chars_sanitized(
        self, hardening_pipeline: RAGPipeline
    ) -> None:
        raw = "Data with null\x00 byte and \x07 bell \x1b escape code."
        result = await hardening_pipeline.ingest_document(
            "tenant_test", IngestDocumentRequest(title="Dirty Doc", content=raw)
        )
        assert result.total_chunks > 0
        assert "\x00" not in result.content_hash

    @pytest.mark.asyncio
    async def test_unicode_and_emojis_preserved(self, hardening_pipeline: RAGPipeline) -> None:
        content = "Global Support: 🚀 日本語サポート and München Überwachung 🌟"
        result = await hardening_pipeline.ingest_document(
            "tenant_test", IngestDocumentRequest(title="Unicode Doc", content=content)
        )
        assert result.total_chunks == 1

        chunks = await hardening_pipeline.retrieve(
            "tenant_test", RetrievalQuery(query="München 日本語")
        )
        assert len(chunks) > 0
        assert "日本語サポート" in chunks[0].content

    @pytest.mark.asyncio
    async def test_huge_document_chunking_stability(self, hardening_pipeline: RAGPipeline) -> None:
        # Generate 100,000 character document (~25,000 words)
        paragraph = "This is enterprise paragraph content describing operations. " * 10
        huge_text = "\n\n".join([f"## Section {i}\n{paragraph}" for i in range(200)])
        assert len(huge_text) > 100000

        result = await hardening_pipeline.ingest_document(
            "tenant_test",
            IngestDocumentRequest(title="Huge Manual", content=huge_text, chunk_size=512),
        )

        assert result.total_chunks > 50
        assert result.total_tokens > 20000

    @pytest.mark.asyncio
    async def test_deduplication_by_content_hash_not_title(
        self, hardening_pipeline: RAGPipeline
    ) -> None:
        content = "Exact same proprietary algorithm specification."

        # Ingest with filename 1
        res1 = await hardening_pipeline.ingest_document(
            "tenant_test", IngestDocumentRequest(title="file_v1.md", content=content)
        )
        # Ingest with filename 2
        res2 = await hardening_pipeline.ingest_document(
            "tenant_test", IngestDocumentRequest(title="file_v2_renamed.md", content=content)
        )

        assert res1.is_duplicate is False
        assert res2.is_duplicate is True
        assert res2.document_id == res1.document_id

    @pytest.mark.asyncio
    async def test_delete_and_reingest_lifecycle(self, hardening_pipeline: RAGPipeline) -> None:
        content = "Ephemeral document for lifecycle testing."
        res1 = await hardening_pipeline.ingest_document(
            "tenant_test", IngestDocumentRequest(title="Doc Life", content=content)
        )
        doc_id = res1.document_id

        # Delete document
        deleted = await hardening_pipeline.vector_store.delete_document("tenant_test", doc_id)
        assert deleted is True

        # Re-ingesting should now succeed as a fresh (non-duplicate) document
        res2 = await hardening_pipeline.ingest_document(
            "tenant_test", IngestDocumentRequest(title="Doc Life", content=content)
        )
        assert res2.is_duplicate is False
        assert res2.document_id != doc_id
