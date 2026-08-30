"""
AegisAI — Phase 8.2 TrainingOps Dataset Unicode Normalizer & Special-Token Guard

Implements deterministic Unicode NFKC canonicalization, zero-width obfuscation detection,
line-ending normalization, and special control-token screening.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Final

# Zero-width, invisible, and bidirectional control characters used in prompt obfuscation
ZERO_WIDTH_AND_BIDI_CHARS: Final[frozenset[str]] = frozenset(
    [
        "\u200b",  # Zero-width space
        "\u200c",  # Zero-width non-joiner
        "\u200d",  # Zero-width joiner
        "\u200e",  # Left-to-right mark
        "\u200f",  # Right-to-left mark
        "\u202a",  # Left-to-right embedding
        "\u202b",  # Right-to-left embedding
        "\u202c",  # Pop directional formatting
        "\u202d",  # Left-to-right override
        "\u202e",  # Right-to-left override
        "\u2060",  # Word joiner
        "\ufeff",  # Zero-width no-break space / BOM
    ]
)

# Known model control delimiters that must not appear in untrusted raw sample content
DANGEROUS_CONTROL_TOKENS: Final[tuple[str, ...]] = (
    # ChatML
    "<|im_start|>",
    "<|im_end|>",
    # Llama 3 / 3.1
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    # Mistral / Llama 2
    "[INST]",
    "[/INST]",
    "<s>",
    "</s>",
    # Generic / OpenAI / Anthropic
    "<|endoftext|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
)


def contains_zero_width_characters(text: str) -> bool:
    """Checks whether the text contains any zero-width or bidirectional control characters."""
    return any(ch in ZERO_WIDTH_AND_BIDI_CHARS for ch in text)


def strip_zero_width_characters(text: str) -> str:
    """Removes zero-width and bidirectional control characters from text."""
    return "".join(ch for ch in text if ch not in ZERO_WIDTH_AND_BIDI_CHARS)


def normalize_unicode_text(text: str, *, strip_zero_width: bool = True) -> str:
    """
    Applies deterministic canonical normalization:
    1. Unicode NFKC normalization.
    2. Standardizes CRLF and CR line endings to LF.
    3. Strips zero-width and bidi control code points if enabled.
    """
    # 1. NFKC canonicalization
    normalized = unicodedata.normalize("NFKC", text)

    # 2. Line ending normalization
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")

    # 3. Zero-width character stripping
    if strip_zero_width:
        normalized = strip_zero_width_characters(normalized)

    return normalized


def find_special_token_collisions(text: str) -> list[str]:
    """
    Detects unauthorized model control delimiters in user-controlled dataset text.
    Returns list of discovered forbidden token sequences.
    """
    found_tokens: list[str] = []
    # Search for exact token occurrences
    for token in DANGEROUS_CONTROL_TOKENS:
        if token in text:
            found_tokens.append(token)
    return found_tokens


def estimate_token_count(text: str) -> int:
    """
    Fast, deterministic heuristic token count estimator for dataset diagnostics.
    Approximates BPE token count based on whitespace and punctuation splits (avg 3.5-4 chars/tok).
    """
    if not text:
        return 0
    # Words + punctuation clusters
    words = re.findall(r"\w+|[^\w\s]", text, re.UNICODE)
    # Estimate ~1.3 tokens per word on average for code/technical text
    return max(1, int(len(words) * 1.15) if len(words) > 0 else len(text) // 4)
