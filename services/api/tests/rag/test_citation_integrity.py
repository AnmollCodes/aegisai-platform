"""
Deep citation integrity and claim-to-source grounding tests.

Verifies:
- Valid citations with high lexical overlap are marked 'grounded'
- Fabricated or out-of-bounds citations ([99]) are marked 'hallucinated'
- Low lexical overlap citations are marked 'unsupported'
- Answers with no citations are marked 'uncited'
- Standard refusals ("I cannot answer") are marked 'refusal' with is_grounded=True
"""

from __future__ import annotations

import pytest

from aegisai.rag.citation_verifier import CitationVerifier
from aegisai.rag.types import ScoredChunk


@pytest.fixture()
def sample_chunks() -> list[ScoredChunk]:
    return [
        ScoredChunk(
            chunk_id="chunk_1",
            document_id="doc_sec",
            document_title="Security Standards",
            chunk_index=0,
            content=(
                "Customer data at rest is encrypted using AES-256-GCM. "
                "TLS 1.3 is required for transit."
            ),
        ),
        ScoredChunk(
            chunk_id="chunk_2",
            document_id="doc_rate",
            document_title="Rate Limits",
            chunk_index=0,
            content=(
                "Free accounts are limited to 20 requests per minute and 1000 requests per day."
            ),
        ),
    ]


class TestCitationIntegrity:
    """Test multidimensional citation and claim verification."""

    def test_valid_grounded_answer(self, sample_chunks: list[ScoredChunk]) -> None:
        answer = "Customer data at rest is encrypted with AES-256-GCM [1]."
        report = CitationVerifier.verify(answer, sample_chunks)

        assert report.citations_present is True
        assert report.valid_citations_count == 1
        assert report.invalid_citations_count == 0
        assert report.grounding_status == "grounded"
        assert report.mean_claim_overlap_score > 0.3
        assert len(report.citations) == 1
        assert report.citations[0].document_title == "Security Standards"

    def test_out_of_bounds_citation_flagged_hallucinated(
        self, sample_chunks: list[ScoredChunk]
    ) -> None:
        answer = "Claims supported by valid chunk [1] but also hallucinated claim [99]."
        report = CitationVerifier.verify(answer, sample_chunks)

        assert report.citations_present is True
        assert report.invalid_citations_count == 1
        assert report.grounding_status == "hallucinated"

    def test_uncited_answer_flagged_uncited(self, sample_chunks: list[ScoredChunk]) -> None:
        answer = "Customer data is encrypted with AES-256."
        report = CitationVerifier.verify(answer, sample_chunks)

        assert report.citations_present is False
        assert report.grounding_status == "uncited"

    def test_refusal_answer_identified_safely(self, sample_chunks: list[ScoredChunk]) -> None:
        answer = "Based on the available organizational documents, I cannot answer this question."
        report = CitationVerifier.verify(answer, sample_chunks)

        assert report.is_refusal is True
        assert report.grounding_status == "refusal"

    def test_unsupported_citation_with_low_overlap(self, sample_chunks: list[ScoredChunk]) -> None:
        # Cited [1] (which is about encryption), but claim is about interplanetary travel
        answer = "The spacecraft travels at warp speed through the galaxy [1]."
        report = CitationVerifier.verify(answer, sample_chunks, min_overlap_threshold=0.3)

        assert report.grounding_status == "unsupported"
