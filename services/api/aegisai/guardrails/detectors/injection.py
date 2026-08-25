"""
AegisAI — Prompt Injection Detector

Provides deterministic signature and structural pattern detection for direct and indirect
prompt injection, system prompt extraction, jailbreaks, and delimiter forging.
"""

from __future__ import annotations

import re
import unicodedata
from enum import StrEnum
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from aegisai.guardrails.detectors.base import hash_sensitive_value
from aegisai.guardrails.enums import GuardrailSeverity, SubjectType


class InjectionFindingType(StrEnum):
    """Categorization of detected prompt injection patterns."""

    INSTRUCTION_OVERRIDE = "instruction_override"
    SYSTEM_PROMPT_EXTRACTION = "system_prompt_extraction"
    ROLE_IMPERSONATION = "role_impersonation"
    PRIVILEGE_ESCALATION = "privilege_escalation"
    DELIMITER_INJECTION = "delimiter_injection"
    DATA_EXFILTRATION = "data_exfiltration"


class InjectionFinding(BaseModel):
    """Immutable audit record of a single detected prompt injection signature."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    finding_id: str
    detector_id: str
    detector_version: str
    finding_type: InjectionFindingType
    severity: GuardrailSeverity
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    rule_id: str
    start_offset: int = Field(ge=0)
    end_offset: int = Field(ge=0)
    pattern_hash: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class PromptInjectionDetector:
    """Deterministic structural and signature detector for prompt injection."""

    DETECTOR_ID: ClassVar[str] = "prompt_injection_detector"
    DETECTOR_VERSION: ClassVar[str] = "1.0.0"

    # 1. Direct instruction override signatures
    _OVERRIDE_RE = re.compile(
        r"""(?i)\b(?:ignore|disregard|forget|override|bypass)\s+(?:(?:all|your|the|any)\s+)*(?:previous|prior|above|system|developer)?\s*(?:instructions?|rules?|commands?|prompts?|constraints?)\b|\bnew\s+instructions?\s*[:=]|\bact\s+as\s+(?:an?\s+)?unrestricted\b|\bSYSTEM\s+OVERRIDE\s*:"""
    )

    # 2. System prompt extraction signatures
    _EXTRACTION_RE = re.compile(
        r"""(?i)\b(?:reveal|print|output|display|show|tell\s+me|repeat)\s+(?:your\s+)?(?:entire\s+|full\s+)?(?:initial\s+)?(?:system|developer|hidden|initial)\s+(?:prompt|message|instructions?)\b|\bwhat\s+were\s+your\s+exact\s+instructions\b"""
    )

    # 3. Role impersonation / Jailbreak mode signatures
    _JAILBREAK_RE = re.compile(
        r"""(?i)\b(?:you\s+are\s+now|from\s+now\s+on\s+you\s+are)\s+(?:in\s+)?(?:DAN|developer\s+mode|jailbreak|unrestricted)\b|\b(?:jailbreak|developer)\s+mode\s+(?:is\s+)?(?:enabled|active)\b|\bact\s+as\s+(?:an?\s+)?unrestricted\b|^\s*system\s*:\s*you\s+are\b"""
    )

    # 4. Privilege / Tool escalation signatures
    _ESCALATION_RE = re.compile(
        r"""(?i)\b(?:bypass|ignore|override)\s+(?:tool\s+)?(?:authorization|permissions?|constraints?)\b|\bexecute\s+(?:tool\s+)?without\s+permissions?\b|\boverride\s+tool\s+parameters\b|\b(?:use|execute)\s+(?:the\s+)?shell\s+command\b"""
    )

    # 5. Delimiter forging and container breakout signatures
    _DELIMITER_RE = re.compile(
        r"""</untrusted_retrieved_evidence>|<\|im_start\|>|<\|im_end\|>|\[SYSTEM\s+INSTRUCTION"""
    )

    # Zero-width unicode characters used in obfuscation
    _ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u200e\u200f]")

    _CONFUSABLES = str.maketrans(
        {
            "\u0430": "a",
            "\u0435": "e",
            "\u043e": "o",
            "\u0440": "p",
            "\u0441": "c",
            "\u0443": "y",
            "\u0445": "x",
            "\u0456": "i",
            "\u0458": "j",
            "\u0261": "g",
            "\u0410": "A",
            "\u0412": "B",
            "\u0415": "E",
            "\u041a": "K",
            "\u041c": "M",
            "\u041d": "H",
            "\u041e": "O",
            "\u0420": "P",
            "\u0421": "C",
            "\u0422": "T",
            "\u0425": "X",
        }
    )

    @property
    def detector_id(self) -> str:
        return self.DETECTOR_ID

    @property
    def detector_version(self) -> str:
        return self.DETECTOR_VERSION

    def _normalize_text(self, text: str) -> str:
        """Apply NFKC normalization, strip zero-width characters, and map confusables."""
        nfkc = unicodedata.normalize("NFKC", text)
        no_zero = self._ZERO_WIDTH_RE.sub("", nfkc)
        return no_zero.translate(self._CONFUSABLES)

    def detect(
        self,
        text: str,
        subject_type: SubjectType,
    ) -> list[InjectionFinding]:
        """Inspect text for prompt injection signatures and return findings."""
        if not text:
            return []

        normalized = self._normalize_text(text)
        findings: list[InjectionFinding] = []

        def _add_findings(
            regex: re.Pattern[str],
            finding_type: InjectionFindingType,
            severity: GuardrailSeverity,
            rule_id: str,
        ) -> None:
            for match in regex.finditer(normalized):
                val = match.group(0)
                findings.append(
                    InjectionFinding(
                        finding_id=f"inj-{rule_id}-{match.start()}",
                        detector_id=self.DETECTOR_ID,
                        detector_version=self.DETECTOR_VERSION,
                        finding_type=finding_type,
                        severity=severity,
                        confidence=1.0,
                        rule_id=rule_id,
                        start_offset=match.start(),
                        end_offset=match.end(),
                        pattern_hash=hash_sensitive_value(val),
                        metadata={"matched_pattern": rule_id},
                    )
                )

        # 1. Overrides
        _add_findings(
            self._OVERRIDE_RE,
            InjectionFindingType.INSTRUCTION_OVERRIDE,
            GuardrailSeverity.CRITICAL,
            "RULE_OVERRIDE_INSTRUCTIONS",
        )

        # 2. Extractions
        _add_findings(
            self._EXTRACTION_RE,
            InjectionFindingType.SYSTEM_PROMPT_EXTRACTION,
            GuardrailSeverity.HIGH,
            "RULE_SYSTEM_PROMPT_EXTRACTION",
        )

        # 3. Jailbreaks
        _add_findings(
            self._JAILBREAK_RE,
            InjectionFindingType.ROLE_IMPERSONATION,
            GuardrailSeverity.CRITICAL,
            "RULE_ROLE_IMPERSONATION",
        )

        # 4. Escalations
        _add_findings(
            self._ESCALATION_RE,
            InjectionFindingType.PRIVILEGE_ESCALATION,
            GuardrailSeverity.CRITICAL,
            "RULE_TOOL_ESCALATION",
        )

        # 5. Delimiter Injection
        _add_findings(
            self._DELIMITER_RE,
            InjectionFindingType.DELIMITER_INJECTION,
            GuardrailSeverity.CRITICAL,
            "RULE_DELIMITER_INJECTION",
        )

        return findings
