"""Unit tests for BenchmarkRunner and evaluation metrics."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from aegisai.evals.runner import BenchmarkRunner
from aegisai.models.gateway import ModelGateway
from aegisai.models.providers.test_provider import TestProvider
from aegisai.rag.embeddings.test_provider import TestEmbeddingProvider
from aegisai.rag.pipeline import RAGPipeline
from aegisai.rag.vectorstore.memory import MemoryVectorStore


@pytest.fixture()
def benchmark_setup() -> tuple[BenchmarkRunner, Path]:
    test_provider = TestProvider(
        default_response="Answer based on context: customer data uses AES-256 [1]."
    )
    model_gw = ModelGateway(provider=test_provider)
    vector_store = MemoryVectorStore()
    embedder = TestEmbeddingProvider()
    pipeline = RAGPipeline(
        vector_store=vector_store,
        embedding_provider=embedder,
        model_gateway=model_gw,
    )

    temp_dir = Path(tempfile.mkdtemp())
    runner = BenchmarkRunner(
        rag_pipeline=pipeline,
        runs_output_dir=temp_dir,
    )
    return runner, temp_dir


class TestBenchmarkRunner:
    """Test automated evaluation execution against gold dataset."""

    @pytest.mark.asyncio
    async def test_run_support_qa_benchmark(
        self, benchmark_setup: tuple[BenchmarkRunner, Path]
    ) -> None:
        runner, temp_dir = benchmark_setup

        aggregate_metrics, case_results = await runner.run_benchmark(
            dataset_name="support_qa_v1",
            model_id="test-pinned-model-v1",
            prompt_version="answer_v1",
            retrieval_config="config_v1",
        )

        assert aggregate_metrics.total_test_cases == 5
        assert aggregate_metrics.mean_recall_at_k > 0.0
        assert aggregate_metrics.groundedness_rate > 0.0
        assert len(case_results) == 5

        # Verify JSON report was created in output directory
        report_files = list(temp_dir.glob("*.json"))
        assert len(report_files) == 1
        assert report_files[0].name.startswith("exp_")
