"""
AegisAI — Document Parser and Cleaner

Parses raw document text, normalizes whitespace, strips noise,
and calculates deterministic SHA-256 content hashes for deduplication.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any


class DocumentParser:
    """Parses and sanitizes input document content."""

    @staticmethod
    def clean_text(raw_text: str) -> str:
        """Normalize whitespace, remove null bytes and control chars."""
        if not raw_text:
            return ""

        # Remove null bytes and non-printable control characters (except newline, tab, cr)
        cleaned = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "", raw_text)

        # Normalize carriage returns
        cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

        # Replace excessive consecutive spaces/tabs within lines
        cleaned = re.sub(r"[ \t]+", " ", cleaned)

        # Limit consecutive newlines to maximum 2 (preserving paragraph breaks)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

        return cleaned.strip()

    @staticmethod
    def compute_hash(cleaned_text: str) -> str:
        """Generate a SHA-256 hash of the normalized content for deduplication."""
        return hashlib.sha256(cleaned_text.encode("utf-8")).hexdigest()

    @classmethod
    def parse(cls, content: str, source_type: str = "text") -> tuple[str, str, dict[str, Any]]:
        """Parse, clean, and extract metadata from document content.

        Returns:
            Tuple of (cleaned_content, sha256_hash, extracted_metadata).
        """
        cleaned = cls.clean_text(content)
        content_hash = cls.compute_hash(cleaned)

        extracted_meta: dict[str, Any] = {
            "source_type": source_type,
            "character_count": len(cleaned),
            "approx_word_count": len(cleaned.split()),
        }

        # Check for markdown headers
        if source_type == "markdown" or "#" in cleaned:
            headers = re.findall(r"^(#{1,6})\s+(.+)$", cleaned, flags=re.MULTILINE)
            if headers:
                extracted_meta["headers"] = [h[1].strip() for h in headers]

        return cleaned, content_hash, extracted_meta
