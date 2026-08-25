"""Integration tests for FastAPI RAG endpoints."""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from aegisai.main import create_app
from aegisai.models.gateway import ModelGateway
from aegisai.models.providers.test_provider import TestProvider
from aegisai.rag.embeddings.test_provider import TestEmbeddingProvider
from aegisai.rag.pipeline import RAGPipeline
from aegisai.rag.vectorstore.memory import MemoryVectorStore
from aegisai.routers.api_v1.rag import get_rag_pipeline


@pytest.fixture()
def app_client() -> AsyncClient:
    app = create_app()
    test_pipeline = RAGPipeline(
        vector_store=MemoryVectorStore(),
        embedding_provider=TestEmbeddingProvider(),
        model_gateway=ModelGateway(
            provider=TestProvider(default_response="Enterprise rate limits are 1200 req/min [1].")
        ),
    )
    app.dependency_overrides[get_rag_pipeline] = lambda: test_pipeline
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver")


class TestRAGEndpoints:
    """Test /api/v1/rag API endpoints."""

    @pytest.mark.asyncio
    async def test_ingest_document_endpoint(self, app_client: AsyncClient) -> None:
        async with app_client as client:
            payload = {
                "title": "API Policy",
                "content": "API rate limits allow 1200 requests per minute on enterprise.",
                "source_type": "markdown",
            }
            res = await client.post(
                "/api/v1/rag/documents",
                json=payload,
                headers={"x-tenant-id": "e2e00000-0000-0000-0000-000000000001"},
            )

            assert res.status_code == 201
            data = res.json()
            assert data["title"] == "API Policy"
            assert data["is_duplicate"] is False
            doc_id = data["document_id"]

            # Test Search Endpoint
            search_res = await client.post(
                "/api/v1/rag/search",
                json={"query": "rate limits enterprise", "top_k": 2},
                headers={"x-tenant-id": "e2e00000-0000-0000-0000-000000000001"},
            )
            assert search_res.status_code == 200
            search_data = search_res.json()
            assert len(search_data) > 0
            assert search_data[0]["document_title"] == "API Policy"

            # Test Query Endpoint
            query_res = await client.post(
                "/api/v1/rag/query",
                json={"query": "What are the enterprise rate limits?"},
                headers={"x-tenant-id": "e2e00000-0000-0000-0000-000000000001"},
            )
            assert query_res.status_code == 200
            query_data = query_res.json()
            assert query_data["answer"] != ""

            # Test Delete Endpoint
            del_res = await client.delete(
                f"/api/v1/rag/documents/{doc_id}",
                headers={"x-tenant-id": "e2e00000-0000-0000-0000-000000000001"},
            )
            assert del_res.status_code == 200
            assert del_res.json()["deleted"] is True
