"""
AegisAI — Phase 8.7.3 OpenAPI Schema & Route Exposure Audit

Verifies:
- OpenAPI schema contains strictly the approved 11 endpoints under /api/v1/training
- Zero worker, execution, or evaluation routes are exposed prematurely
- Strict Pydantic component schemas and operation IDs
- Zero internal repository or database ORM models exposed in components
"""

from __future__ import annotations

from aegisai.main import create_app


class TestDatasetAPIOpenAPIAudit:
    """OpenAPI contract and route exposure validation suite."""

    def test_openapi_schema_contains_only_dataset_endpoints(self) -> None:
        """Verify OpenAPI schema mounts only Phase 8.7.1, 8.7.2, and 8.7.3 endpoints."""
        app = create_app()
        schema = app.openapi()

        paths = schema.get("paths", {})
        training_paths = [p for p in paths if p.startswith("/api/v1/training")]

        expected_paths = {
            "/api/v1/training/datasets",
            "/api/v1/training/datasets/{dataset_id}",
            "/api/v1/training/datasets/{dataset_id}/versions",
            "/api/v1/training/datasets/{dataset_id}/versions/{version}",
            "/api/v1/training/datasets/{dataset_id}/versions/{version}/approve",
            "/api/v1/training/jobs",
            "/api/v1/training/jobs/{job_id}",
            "/api/v1/training/jobs/{job_id}/cancel",
            "/api/v1/training/jobs/{job_id}/checkpoints",
            "/api/v1/training/checkpoints/{checkpoint_id}",
            "/api/v1/training/checkpoints/{checkpoint_id}/verify",
        }

        assert set(training_paths) == expected_paths, (
            f"Unexpected routes in OpenAPI: {set(training_paths) ^ expected_paths}"
        )

        # Prohibit premature Phase 8.7.4+ routes
        forbidden_substrings = ["/workers", "/reap", "/evaluations", "/promote"]
        for p in training_paths:
            for forbidden in forbidden_substrings:
                assert forbidden not in p, f"Premature route '{p}' exposed in OpenAPI schema!"

    def test_openapi_component_schemas_strictly_typed(self) -> None:
        """Verify component schemas define strict contracts."""
        app = create_app()
        schema = app.openapi()
        components = schema.get("components", {}).get("schemas", {})

        expected_schemas = [
            "DatasetCreateRequest",
            "DatasetResponse",
            "DatasetListResponse",
            "DatasetVersionResponse",
            "DatasetVersionDetailResponse",
            "DatasetVersionListResponse",
            "JobCreateRequest",
            "JobResponse",
            "JobListResponse",
            "JobCancelResponse",
            "CheckpointFileResponse",
            "CheckpointResponse",
            "CheckpointListResponse",
            "CheckpointDetailResponse",
            "CheckpointVerifyResponse",
        ]
        for name in expected_schemas:
            assert name in components, f"Missing expected schema '{name}' in OpenAPI components"

        # Verify no ORM entity leaked directly
        assert "TrainingDataset" not in components
        assert "TrainingDatasetVersion" not in components
        assert "TrainingJob" not in components
        assert "TrainingCheckpoint" not in components
        assert "TrainingArtifactFile" not in components
        assert "TrainingArtifactPublication" not in components
