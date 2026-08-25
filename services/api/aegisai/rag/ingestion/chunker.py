"""
AegisAI — Structure-Aware Recursive Chunker

Splits text into chunks respecting semantic boundaries (paragraphs, sentences)
with configurable chunk size and overlap.
"""

from __future__ import annotations

from typing import Any

from aegisai.rag.types import ChunkMetadata, TextChunk


class TextChunker:
    """Structure-aware recursive text chunker."""

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        separator_hierarchy: list[str] | None = None,
    ) -> None:
        if chunk_overlap >= chunk_size:
            msg = (
                f"chunk_overlap ({chunk_overlap}) must be strictly less "
                f"than chunk_size ({chunk_size})"
            )
            raise ValueError(msg)

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separator_hierarchy or [
            "\n\n",  # Paragraph breaks
            "\n",  # Line breaks
            ". ",  # Sentence breaks
            "? ",
            "! ",
            "; ",
            ", ",
            " ",  # Word breaks
            "",  # Character fallback
        ]

    def _estimate_tokens(self, text: str) -> int:
        """Heuristic token estimation (~4 characters per token for English)."""
        return max(1, len(text) // 4)

    def _split_text_recursive(self, text: str, separators: list[str]) -> list[str]:
        """Split text recursively using decreasing priority separators."""
        final_chunks: list[str] = []
        if not separators:
            return [text]

        separator = separators[0]
        remaining_separators = separators[1:]

        if separator == "":
            # Character level split
            splits = list(text)
        elif separator in text:
            splits = text.split(separator)
        else:
            return self._split_text_recursive(text, remaining_separators)

        accumulated = ""
        for s in splits:
            item = s if separator == "" else s + separator
            if not item.strip():
                continue

            if len(accumulated) + len(item) <= self.chunk_size:
                accumulated += item
            else:
                if accumulated.strip():
                    final_chunks.append(accumulated.strip())
                if len(item) > self.chunk_size and remaining_separators:
                    # Item itself is larger than chunk_size, recurse on it
                    sub_chunks = self._split_text_recursive(item, remaining_separators)
                    final_chunks.extend(sub_chunks)
                    accumulated = ""
                else:
                    accumulated = item

        if accumulated.strip():
            final_chunks.append(accumulated.strip())

        return final_chunks

    def chunk(
        self,
        text: str,
        document_id: str = "",
        document_title: str = "",
        custom_metadata: dict[str, Any] | None = None,
    ) -> list[TextChunk]:
        """Split document text into indexed TextChunks with overlap and metadata.

        Args:
            text: Normalized document content.
            document_id: Parent document identifier.
            document_title: Document title.
            custom_metadata: Additional metadata to attach.

        Returns:
            List of TextChunk instances.
        """
        if not text or not text.strip():
            return []

        raw_chunks = self._split_text_recursive(text.strip(), self.separators)

        # Apply overlap stitching if needed
        overlapped_chunks: list[str] = []
        for i, chunk_str in enumerate(raw_chunks):
            if i > 0 and self.chunk_overlap > 0:
                prev = raw_chunks[i - 1]
                # Take overlap characters from end of previous chunk
                overlap_text = (
                    prev[-self.chunk_overlap :] if len(prev) > self.chunk_overlap else prev
                )
                # Avoid slicing in the middle of a word if possible
                first_space = overlap_text.find(" ")
                if first_space != -1 and first_space < len(overlap_text) - 5:
                    overlap_text = overlap_text[first_space + 1 :]
                combined = f"{overlap_text} {chunk_str}".strip()
                overlapped_chunks.append(combined)
            else:
                overlapped_chunks.append(chunk_str)

        total = len(overlapped_chunks)
        result: list[TextChunk] = []

        for idx, content_str in enumerate(overlapped_chunks):
            meta = ChunkMetadata(
                document_id=document_id,
                document_title=document_title,
                chunk_index=idx,
                total_chunks=total,
                custom_metadata=custom_metadata or {},
            )
            result.append(
                TextChunk(
                    document_id=document_id,
                    chunk_index=idx,
                    content=content_str,
                    token_count=self._estimate_tokens(content_str),
                    metadata=meta,
                )
            )

        return result
