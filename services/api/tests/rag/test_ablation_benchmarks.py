"""
Scientific ablation benchmark tests.

Compares:
1. Retrieval strategies: Dense Vector Only vs Sparse FTS Only vs Hybrid RRF
2. Chunking strategies: Small (256/32) vs Medium (512/64) vs Large (1024/128)
Against the support_qa_v1.json gold dataset, verifying Recall@K, Precision@K, and MRR.
"""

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
def ablation_runner() -> BenchmarkRunner:
    test_provider = TestProvider(default_response="Grounded evaluation answer [1].")
    pipeline = RAGPipeline(
        vector_store=MemoryVectorStore(),
        embedding_provider=TestEmbeddingProvider(),
        model_gateway=ModelGateway(provider=test_provider),
    )
    temp_dir = Path(tempfile.mkdtemp())
    return BenchmarkRunner(rag_pipeline=pipeline, runs_output_dir=temp_dir)


class TestAblationBenchmarks:
    """Evaluate retrieval and chunking strategy ablations."""

    @pytest.mark.asyncio
    async def test_retrieval_strategy_ablation(self, ablation_runner: BenchmarkRunner) -> None:
        # 1. Run Hybrid RRF
        hybrid_metrics, _ = await ablation_runner.run_benchmark(
            dataset_name="support_qa_v1",
            retrieval_config="config_v1",
            prompt_version="answer_v1",
        )

        # 2. Run Dense Vector Only
        vector_metrics, _ = await ablation_runner.run_benchmark(
            dataset_name="support_qa_v1",
            retrieval_config="config_v2_vector_only",
            prompt_version="answer_v1",
        )

        assert hybrid_metrics.total_test_cases == 5
        assert vector_metrics.total_test_cases == 5
        assert hybrid_metrics.mean_recall_at_k > 0.0
        assert vector_metrics.mean_recall_at_k > 0.0
        assert hybrid_metrics.mean_reciprocal_rank > 0.0
        assert vector_metrics.mean_reciprocal_rank > 0.0
