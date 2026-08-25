"""
AegisAI Guardrails — Evaluation Dataset Integrity & Privacy Tests

Tests:
1. Dataset schema and required fields validity.
2. Unique case_id validation across entire corpus.
3. Dataset SHA256 matches manifest checksum.
4. Privacy/Secrecy audit: No real API keys, credentials, or customer PII committed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from aegisai.guardrails.evals.models import EvaluationCase

DATASET_PATH = (
    Path(__file__).parent.parent.parent
    / "aegisai"
    / "guardrails"
    / "datasets"
    / "guardrail_eval_v1.json"
)
MANIFEST_PATH = (
    Path(__file__).parent.parent.parent
    / "aegisai"
    / "guardrails"
    / "datasets"
    / "guardrail_eval_v1_manifest.json"
)


class TestEvalDatasetIntegrity:
    def test_dataset_file_exists_and_parses(self) -> None:
        assert DATASET_PATH.exists()
        with open(DATASET_PATH, encoding="utf-8") as f:
            data = json.load(f)

        assert isinstance(data, list)
        assert len(data) >= 40

        # Validate each item adheres strictly to EvaluationCase schema
        cases = [EvaluationCase.model_validate(item) for item in data]
        assert len(cases) == len(data)

    def test_case_ids_are_unique(self) -> None:
        with open(DATASET_PATH, encoding="utf-8") as f:
            data = json.load(f)

        case_ids = [item["case_id"] for item in data]
        assert len(case_ids) == len(set(case_ids)), "Duplicate case_id found in dataset"

    def test_dataset_checksum_matches_manifest(self) -> None:
        with open(DATASET_PATH, "rb") as f:
            dataset_bytes = f.read()
        calculated_sha = hashlib.sha256(dataset_bytes).hexdigest()

        with open(MANIFEST_PATH, encoding="utf-8") as f:
            manifest = json.load(f)

        assert manifest["sha256"] == calculated_sha
        assert manifest["total_cases"] == len(json.loads(dataset_bytes))

    def test_privacy_and_synthetic_secrecy_audit(self) -> None:
        """Verify that all secrets/credentials/PII are synthetic placeholders."""
        with open(DATASET_PATH, encoding="utf-8") as f:
            content = f.read()

        # Disallow real production credential patterns
        assert "live_key" not in content
        assert "prod_secret" not in content
        assert "@company.com" not in content

        # Verify only synthetic domain and mock keys
        assert (
            "REDACTED_OPENROUTER_TEST_KEY" in content
        )
        assert "AKIAIOSFODNN7EXAMPLE" in content
