"""
AegisAI — DLP Redaction Service

Applies safe right-to-left span replacements to redact detected secrets, credentials,
and PII without offset shifting or raw secret exposure.
"""

from __future__ import annotations

from aegisai.guardrails.decisions import TransformationResult
from aegisai.guardrails.detectors.base import (
    DLPFinding,
    FindingCategory,
    hash_sensitive_value,
)
from aegisai.guardrails.enums import TransformationType


class DLPRedactionService:
    """Provides non-destructive, deterministic redaction of sensitive spans."""

    _CATEGORY_PLACEHOLDERS: dict[FindingCategory, str] = {
        FindingCategory.SECRET: "[REDACTED_SECRET]",
        FindingCategory.CREDENTIAL: "[REDACTED_CREDENTIAL]",
        FindingCategory.PII: "[REDACTED_PII]",
    }

    def redact(
        self,
        text: str,
        findings: list[DLPFinding],
    ) -> TransformationResult:
        """Replace detected sensitive spans with safe category placeholders.

        Applies replacements right-to-left (descending start offset) to prevent
        offset drift across multiple findings.
        """
        if not findings or not text:
            original_hash = hash_sensitive_value(text)
            return TransformationResult(
                transformation_type=TransformationType.NONE,
                content_changed=False,
                safe_content=text,
                original_hash=original_hash,
                transformed_hash=original_hash,
            )

        # 1. Deduplicate & resolve overlapping spans
        # (sort by start_offset asc, then end_offset desc)
        sorted_findings = sorted(findings, key=lambda f: (f.start_offset, -f.end_offset))
        merged_spans: list[tuple[int, int, FindingCategory]] = []

        for f in sorted_findings:
            if not merged_spans:
                merged_spans.append((f.start_offset, f.end_offset, f.finding_type.category))
            else:
                prev_start, prev_end, prev_cat = merged_spans[-1]
                # If current finding overlaps or touches previous finding
                if f.start_offset <= prev_end:
                    new_end = max(prev_end, f.end_offset)
                    # Higher priority category wins (SECRET > CREDENTIAL > PII)
                    new_cat = (
                        FindingCategory.SECRET
                        if FindingCategory.SECRET in (prev_cat, f.finding_type.category)
                        else (
                            FindingCategory.CREDENTIAL
                            if FindingCategory.CREDENTIAL in (prev_cat, f.finding_type.category)
                            else FindingCategory.PII
                        )
                    )
                    merged_spans[-1] = (prev_start, new_end, new_cat)
                else:
                    merged_spans.append((f.start_offset, f.end_offset, f.finding_type.category))

        # 2. Apply replacements right-to-left
        chars = list(text)
        for start, end, category in reversed(merged_spans):
            placeholder = self._CATEGORY_PLACEHOLDERS.get(category, "[REDACTED_DATA]")
            chars[start:end] = list(placeholder)

        safe_content = "".join(chars)
        original_hash = hash_sensitive_value(text)
        transformed_hash = hash_sensitive_value(safe_content)

        # Determine dominant transformation type
        has_secret = any(c == FindingCategory.SECRET for _, _, c in merged_spans)
        has_cred = any(c == FindingCategory.CREDENTIAL for _, _, c in merged_spans)
        transform_type = (
            TransformationType.REDACT_SECRET
            if has_secret or has_cred
            else TransformationType.REDACT_PII
        )

        return TransformationResult(
            transformation_type=transform_type,
            content_changed=safe_content != text,
            safe_content=safe_content,
            original_hash=original_hash,
            transformed_hash=transformed_hash,
        )
