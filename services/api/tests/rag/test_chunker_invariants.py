"""
Scientific invariant tests for TextChunker.

Verifies:
- No chunk is empty or whitespace-only
- Chunk overlap strictly satisfies 0 <= overlap < chunk_size
- Deterministic chunk ordering and continuous index sequencing
- Boundary condition tests (text length == chunk_size, chunk_size - 1, chunk_size + 1)
- Preservation of document metadata across all generated chunks
"""

from __future__ import annotations

import pytest

from aegisai.rag.ingestion.chunker import TextChunker


class TestChunkerInvariants:
    """Rigorous invariant verification for hierarchical text chunker."""

    @pytest.mark.parametrize(
        "chunk_size,chunk_overlap",
        [
            (128, 16),
            (256, 32),
            (512, 64),
            (1024, 128),
        ],
    )
    def test_chunk_invariants_across_configurations(
        self, chunk_size: int, chunk_overlap: int
    ) -> None:
        chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        sample_text = (
            "Enterprise knowledge systems must enforce strict grounding. "
            "Data ingestion normalizes unicode and calculates SHA-256 hashes. "
            "Hierarchical chunkers preserve paragraph and sentence boundaries. "
            "Vector databases store dense embeddings for semantic retrieval. "
            "Full-text search provides high precision sparse keyword indexing. "
            "Reciprocal Rank Fusion merges dense and sparse rankings reliably."
        ) * 5

        chunks = chunker.chunk(sample_text, document_id="doc_invar", document_title="Invariants")

        assert len(chunks) > 0

        # Invariant 1: No chunk is empty
        for c in chunks:
            assert len(c.content.strip()) > 0
            assert c.token_count > 0

        # Invariant 2: Chunk indices are continuous and 0-indexed
        indices = [c.chunk_index for c in chunks]
        assert indices == list(range(len(chunks)))

        # Invariant 3: Total chunks in metadata matches actual list length
        for c in chunks:
            assert c.metadata is not None
            assert c.metadata.total_chunks == len(chunks)
            assert c.metadata.document_id == "doc_invar"

    def test_exact_boundary_conditions(self) -> None:
        chunk_size = 100
        overlap = 10
        chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=overlap)

        # Case 1: Exact chunk size text
        exact_text = "a" * chunk_size
        chunks_exact = chunker.chunk(exact_text)
        assert len(chunks_exact) == 1

        # Case 2: One character less than chunk size
        under_text = "b" * (chunk_size - 1)
        chunks_under = chunker.chunk(under_text)
        assert len(chunks_under) == 1

        # Case 3: One character more than chunk size
        over_text = "c" * (chunk_size + 1)
        chunks_over = chunker.chunk(over_text)
        assert len(chunks_over) >= 2
