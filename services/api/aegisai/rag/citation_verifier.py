"""
AegisAI — Citation Verification and Grounding Engine

Distinguishes:
1. Citation Presence (did the response produce bracketed citations?)
2. Citation Validity (are all cited indices within the retrieved context bounds?)
3. Source-to-Claim Groundedness (does cited chunk have lexical evidence for claim?)
4. Refusal Integrity (did the model correctly decline when evidence was absent?)
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from aegisai.rag.types import Citation, ScoredChunk


class ClaimVerification(BaseModel):
    """Verification analysis for an individual cited claim sentence."""

    claim_text: str
    cited_index: int
    chunk_id: str | None = None
    is_in_bounds: bool = False
    lexical_overlap_score: float = 0.0
    is_substantiated: bool = False


class CitationVerificationReport(BaseModel):
    """Comprehensive citation and grounding integrity audit."""

    citations_present: bool = False
    total_citations_found: int = 0
    valid_citations_count: int = 0
    invalid_citations_count: int = 0
    is_refusal: bool = False
    grounding_status: Literal["grounded", "unsupported", "refusal", "hallucinated", "uncited"]
    mean_claim_overlap_score: float = 0.0
    claims: list[ClaimVerification] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)


class CitationVerifier:
    """Verifies citation indices and claim-to-source alignment."""

    REFUSAL_TRIGGERS = [
        "cannot answer",
        "can't answer",
        "insufficient information",
        "not provided in the context",
        "not mentioned in the documents",
        "no relevant organizational",
        "based on the available organizational documents, i cannot",
    ]

    @classmethod
    def is_refusal_response(cls, answer: str) -> bool:
        """Detect if the model explicitly refused to answer due to missing context."""
        lowered = answer.lower()
        return any(t in lowered for t in cls.REFUSAL_TRIGGERS)

    @classmethod
    def verify(
        cls,
        answer: str,
        retrieved_chunks: list[ScoredChunk],
        min_overlap_threshold: float = 0.15,
    ) -> CitationVerificationReport:
        """Perform multi-dimensional citation and source grounding audit."""
        # 1. Check for explicit refusal
        if cls.is_refusal_response(answer):
            return CitationVerificationReport(
                citations_present=False,
                total_citations_found=0,
                valid_citations_count=0,
                invalid_citations_count=0,
                is_refusal=True,
                grounding_status="refusal",
                mean_claim_overlap_score=1.0,
                claims=[],
                citations=[],
            )

        # 2. Extract citations sentence by sentence
        # Split sentences by period/newline
        sentences = re.split(r"(?<=[.?!])\s+|\n+", answer.strip())
        claims: list[ClaimVerification] = []
        valid_citations: list[Citation] = []

        total_cited = 0
        valid_cited = 0
        invalid_cited = 0
        overlap_scores: list[float] = []

        seen_indices: set[int] = set()

        for sent in sentences:
            sent_clean = sent.strip()
            if not sent_clean:
                continue

            matches = re.findall(r"\[(\d+)\]", sent_clean)
            if not matches:
                continue

            # Strip citation tags from claim text for lexical comparison
            claim_raw = re.sub(r"\[\d+\]", "", sent_clean).strip()
            claim_words = set(re.findall(r"\w+", claim_raw.lower()))

            for m in matches:
                idx = int(m)
                total_cited += 1
                chunk_idx = idx - 1

                if 0 <= chunk_idx < len(retrieved_chunks):
                    valid_cited += 1
                    chunk = retrieved_chunks[chunk_idx]
                    chunk_words = set(re.findall(r"\w+", chunk.content.lower()))

                    # Compute non-trivial token overlap (excluding words < 3 chars)
                    sig_claim = {w for w in claim_words if len(w) > 3}
                    sig_chunk = {w for w in chunk_words if len(w) > 3}

                    if sig_claim:
                        overlap = len(sig_claim.intersection(sig_chunk)) / len(sig_claim)
                    else:
                        overlap = 1.0

                    is_substantiated = overlap >= min_overlap_threshold
                    overlap_scores.append(overlap)

                    claims.append(
                        ClaimVerification(
                            claim_text=claim_raw,
                            cited_index=idx,
                            chunk_id=chunk.chunk_id,
                            is_in_bounds=True,
                            lexical_overlap_score=round(overlap, 3),
                            is_substantiated=is_substantiated,
                        )
                    )

                    if idx not in seen_indices:
                        seen_indices.add(idx)
                        snippet = chunk.content[:150] + ("..." if len(chunk.content) > 150 else "")
                        valid_citations.append(
                            Citation(
                                citation_index=idx,
                                chunk_id=chunk.chunk_id,
                                document_id=chunk.document_id,
                                document_title=chunk.document_title,
                                quote_snippet=snippet,
                                relevance_score=chunk.final_score,
                            )
                        )
                else:
                    # Out of bounds citation
                    invalid_cited += 1
                    overlap_scores.append(0.0)
                    claims.append(
                        ClaimVerification(
                            claim_text=claim_raw,
                            cited_index=idx,
                            chunk_id=None,
                            is_in_bounds=False,
                            lexical_overlap_score=0.0,
                            is_substantiated=False,
                        )
                    )

        mean_overlap = sum(overlap_scores) / len(overlap_scores) if overlap_scores else 0.0

        # Determine overall grounding status
        if total_cited == 0:
            status = "uncited"
        elif invalid_cited > 0:
            status = "hallucinated"
        elif mean_overlap < min_overlap_threshold:
            status = "unsupported"
        else:
            status = "grounded"

        return CitationVerificationReport(
            citations_present=total_cited > 0,
            total_citations_found=total_cited,
            valid_citations_count=valid_cited,
            invalid_citations_count=invalid_cited,
            is_refusal=False,
            grounding_status=status,
            mean_claim_overlap_score=round(mean_overlap, 3),
            claims=claims,
            citations=valid_citations,
        )
