"""Unit tests for TextChunker."""

from __future__ import annotations

import pytest

from aegisai.rag.ingestion.chunker import TextChunker


class TestTextChunker:
    """Test recursive chunking, overlap, and token counts."""

    def test_invalid_overlap_raises_value_error(self) -> None:
        with pytest.raises(ValueError) as exc_info:
            TextChunker(chunk_size=100, chunk_overlap=100)
        assert "chunk_overlap" in str(exc_info.value)

    def test_empty_string_returns_empty_list(self) -> None:
        chunker = TextChunker(chunk_size=200, chunk_overlap=20)
        assert chunker.chunk("") == []
        assert chunker.chunk("   \n\n  ") == []

    def test_small_text_produces_single_chunk(self) -> None:
        chunker = TextChunker(chunk_size=500, chunk_overlap=50)
        text = "This is a single short sentence."
        chunks = chunker.chunk(text, document_id="doc_1", document_title="Short Doc")

        assert len(chunks) == 1
        assert chunks[0].content == text
        assert chunks[0].document_id == "doc_1"
        assert chunks[0].chunk_index == 0
        assert chunks[0].metadata is not None
        assert chunks[0].metadata.total_chunks == 1

    def test_multiparagraph_chunking_with_overlap(self) -> None:
        chunker = TextChunker(chunk_size=120, chunk_overlap=30)
        paragraphs = [
            "Paragraph one gives background on the system architecture and goals.",
            "Paragraph two explains the security policy and encryption algorithms.",
            "Paragraph three covers disaster recovery and automated backup schedules.",
        ]
        full_text = "\n\n".join(paragraphs)
        chunks = chunker.chunk(full_text, document_id="doc_multi", document_title="Multi Doc")

        assert len(chunks) >= 3
        # Check chunk indices are sequential
        for idx, c in enumerate(chunks):
            assert c.chunk_index == idx
            assert c.token_count > 0
            assert c.document_id == "doc_multi"
