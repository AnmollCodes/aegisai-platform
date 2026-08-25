"""Unit tests for citation extraction and grounding verification."""

from __future__ import annotations

from aegisai.rag.pipeline import RAGPipeline
from aegisai.rag.types import ScoredChunk


class TestCitations:
    """Test citation extraction from answers."""

    def test_extract_single_and_multiple_citations(self) -> None:
        chunks = [
            ScoredChunk(
                chunk_id="c_1",
                document_id="doc_1",
                document_title="Security Document",
                chunk_index=0,
                content="AES-256-GCM is used for encryption at rest.",
            ),
            ScoredChunk(
                chunk_id="c_2",
                document_id="doc_2",
                document_title="TLS Document",
                chunk_index=0,
                content="TLS 1.3 is required for all transit.",
            ),
        ]

        answer = "Data at rest uses AES-256 [1], while data in transit uses TLS 1.3 [2]."
        citations = RAGPipeline.extract_citations(answer, chunks)

        assert len(citations) == 2
        assert citations[0].citation_index == 1
        assert citations[0].document_title == "Security Document"
        assert citations[1].citation_index == 2
        assert citations[1].document_title == "TLS Document"

    def test_out_of_range_citation_ignored_safely(self) -> None:
        chunks = [
            ScoredChunk(
                chunk_id="c_1",
                document_id="doc_1",
                document_title="Doc 1",
                chunk_index=0,
                content="Only one chunk exists.",
            )
        ]
        answer = "Claim from chunk 1 [1] and hallucinated claim [99]."
        citations = RAGPipeline.extract_citations(answer, chunks)

        assert len(citations) == 1
        assert citations[0].citation_index == 1
