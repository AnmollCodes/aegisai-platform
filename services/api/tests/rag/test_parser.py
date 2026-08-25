"""Unit tests for DocumentParser."""

from __future__ import annotations

from aegisai.rag.ingestion.parser import DocumentParser


class TestDocumentParser:
    """Test text cleaning, hashing, and metadata extraction."""

    def test_clean_whitespace_and_null_bytes(self) -> None:
        raw = "Hello \x00 world!\r\n\r\n\r\nThis   is  a\ttest.\n\n\n\nFinal line."
        cleaned = DocumentParser.clean_text(raw)
        assert "\x00" not in cleaned
        assert "\r" not in cleaned
        assert "   " not in cleaned
        assert "\n\n\n" not in cleaned
        assert "This is a test." in cleaned

    def test_deterministic_sha256_hash(self) -> None:
        text1 = "Security Policy: Encrypt all data with AES-256."
        text2 = "Security Policy: Encrypt all data with AES-256."
        text3 = "Different text."

        h1 = DocumentParser.compute_hash(text1)
        h2 = DocumentParser.compute_hash(text2)
        h3 = DocumentParser.compute_hash(text3)

        assert h1 == h2
        assert len(h1) == 64
        assert h1 != h3

    def test_markdown_header_extraction(self) -> None:
        content = (
            "# Main Title\n\n"
            "Introduction text.\n\n"
            "## Subsection A\n\n"
            "Details on A.\n\n"
            "### Deep Subsection B\n\n"
            "Details on B."
        )
        cleaned, h, meta = DocumentParser.parse(content, source_type="markdown")
        assert meta["source_type"] == "markdown"
        assert "headers" in meta
        assert meta["headers"] == ["Main Title", "Subsection A", "Deep Subsection B"]
        assert meta["character_count"] > 0
