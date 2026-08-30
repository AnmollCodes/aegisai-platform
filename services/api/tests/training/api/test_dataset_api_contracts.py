"""
AegisAI — Unit Tests for Dataset API Contracts & Schema Validation

Verifies:
- Pydantic v2 strict request models rejecting unknown/extra fields (extra="forbid")
- Defense against mass assignment of server-owned fields (tenant_id, created_at, status)
- Safe identifier regex validation for dataset IDs and version strings
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from aegisai.training.api_contracts import (
    DatasetCreateRequest,
)


class TestDatasetAPIContracts:
    """Test suite for strict schema enforcement and mass assignment protection."""

    def test_dataset_create_request_valid(self) -> None:
        """Valid dataset create payload succeeds."""
        req = DatasetCreateRequest(
            dataset_id="customer-support-v1",
            name="Customer Support Data",
            description="Fine-tuning dataset for customer queries",
        )
        assert req.dataset_id == "customer-support-v1"
        assert req.name == "Customer Support Data"
        assert req.description == "Fine-tuning dataset for customer queries"

    def test_dataset_create_request_rejects_extra_fields(self) -> None:
        """Extra fields (mass assignment attempts) must be rejected with ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            DatasetCreateRequest.model_validate(
                {
                    "dataset_id": "customer-support-v1",
                    "name": "Customer Support Data",
                    "tenant_id": "malicious-tenant-override",
                    "created_at": "2026-01-01T00:00:00Z",
                    "status": "APPROVED",
                }
            )
        err_msg = str(exc_info.value)
        assert "Extra inputs are not permitted" in err_msg or "extra_forbidden" in err_msg

    def test_dataset_create_request_rejects_invalid_id_regex(self) -> None:
        """Dataset ID must match strict alphanumeric hyphen/underscore pattern."""
        invalid_ids = [
            "ab",  # too short (<3)
            "Dataset_Upper",  # uppercase not allowed
            "../../etc/passwd",  # path traversal
            "data set with spaces",
            "data/set",
            "data@domain",
        ]
        for bad_id in invalid_ids:
            with pytest.raises(ValidationError):
                DatasetCreateRequest(
                    dataset_id=bad_id,
                    name="Test Dataset",
                )

    def test_dataset_create_request_rejects_empty_name(self) -> None:
        """Empty dataset name is rejected."""
        with pytest.raises(ValidationError):
            DatasetCreateRequest(
                dataset_id="valid-id-01",
                name="",
            )
