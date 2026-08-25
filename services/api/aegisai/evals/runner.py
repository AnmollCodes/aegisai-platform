"""
AegisAI — Scientific Benchmark Runner

Executes reproducible evaluation runs pinned to:
(model_id, prompt_version, retrieval_config, dataset_version)
Outputs comprehensive JSON experiment reports for comparison.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from aegisai.evals.metrics import AggregateEvalMetrics, MetricsCalculator, TestCaseEvalResult
from aegisai.logging import get_logger
from aegisai.rag.pipeline import RAGPipeline
from aegisai.rag.types import IngestDocumentRequest, RAGQueryRequest, RetrievalQuery

logger = get_logger(__name__)


class BenchmarkRunner:
    """Automated benchmark executor."""

    def __init__(
        self,
        rag_pipeline: RAGPipeline,
        datasets_dir: Path | None = None,
        runs_output_dir: Path | None = None,
    ) -> None:
        self.pipeline = rag_pipeline

        current = Path(__file__).resolve()
        repo_root = current.parents[5] if len(current.parents) > 5 else current.parents[-1]
        for p in current.parents:
            if (p / "evals" / "datasets").exists() or (p / ".git").exists():
                repo_root = p
                break

        self.datasets_dir = datasets_dir or (repo_root / "evals" / "datasets")
        self.runs_output_dir = runs_output_dir or (repo_root / "evals" / "runs")
        self.runs_output_dir.mkdir(parents=True, exist_ok=True)

    def load_dataset(self, dataset_name: str = "support_qa_v1") -> dict[str, Any]:
        """Load dataset JSON from the evals/datasets directory."""
        file_path = self.datasets_dir / f"{dataset_name}.json"
        if not file_path.exists():
            msg = f"Benchmark dataset '{dataset_name}' not found at {file_path}"
            raise FileNotFoundError(msg)
        with open(file_path, encoding="utf-8") as f:
            return cast(dict[str, Any], json.load(f))

    async def run_benchmark(
        self,
        dataset_name: str = "support_qa_v1",
        model_id: str | None = None,
        prompt_version: str = "answer_v1",
        retrieval_config: str = "config_v1",
    ) -> tuple[AggregateEvalMetrics, list[TestCaseEvalResult]]:
        """Execute full benchmark suite against a pinned configuration."""
        dataset = self.load_dataset(dataset_name)
        dataset_version = dataset.get("dataset_version", dataset_name)
        test_tenant = f"eval-tenant-{uuid.uuid4().hex[:8]}"

        logger.info(
            "benchmark_run_started",
            dataset=dataset_version,
            model=model_id or "default",
            prompt=prompt_version,
            config=retrieval_config,
        )

        # 1. Ingest all dataset documents into test tenant
        doc_id_mapping: dict[str, str] = {}
        for doc_item in dataset.get("documents", []):
            ingest_req = IngestDocumentRequest(
                title=doc_item["title"],
                content=doc_item["content"],
                source_type=doc_item.get("source_type", "markdown"),
                metadata={"original_doc_id": doc_item["id"]},
            )
            result = await self.pipeline.ingest_document(tenant_id=test_tenant, request=ingest_req)
            doc_id_mapping[doc_item["id"]] = result.document_id

        # 2. Execute all test cases
        case_results: list[TestCaseEvalResult] = []
        for case in dataset.get("test_cases", []):
            query_str = case["query"]

            # Perform retrieval to measure retrieval IR metrics
            retrieval_cfg = self.pipeline.config_manager.load_config(retrieval_config)
            retrieval_query = RetrievalQuery(
                query=query_str,
                top_k=retrieval_cfg.top_k,
                retrieval_mode=retrieval_cfg.retrieval_mode,
                vector_weight=retrieval_cfg.vector_weight,
                fts_weight=retrieval_cfg.fts_weight,
                rrf_k=retrieval_cfg.rrf_k,
                enable_reranking=retrieval_cfg.enable_reranking,
            )
            retrieved_chunks = await self.pipeline.retrieve(test_tenant, retrieval_query)

            # Map retrieved system document IDs back to original dataset doc IDs
            mapped_retrieved_chunks = []
            for chunk in retrieved_chunks:
                copy = chunk.model_copy()
                orig_id = chunk.metadata.get("original_doc_id", chunk.document_id)
                copy.document_id = orig_id
                mapped_retrieved_chunks.append(copy)

            # Run full generation query
            rag_query_req = RAGQueryRequest(
                query=query_str,
                prompt_version=prompt_version,
                retrieval_config=retrieval_config,
                model=model_id,
            )
            rag_response = await self.pipeline.query(test_tenant, rag_query_req)

            # Score test case
            eval_result = MetricsCalculator.evaluate_test_case(
                test_case=case,
                retrieved_chunks=mapped_retrieved_chunks,
                rag_response=rag_response,
            )
            case_results.append(eval_result)

        # 3. Compute aggregate metrics
        aggregate_metrics = MetricsCalculator.aggregate(
            results=case_results,
            model_id=model_id or "default",
            prompt_version=prompt_version,
            retrieval_config=retrieval_config,
            dataset_version=dataset_version,
        )

        # 4. Save experiment artifact
        experiment_id = f"exp_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        aggregate_metrics.experiment_id = experiment_id

        report_payload = {
            "experiment_id": experiment_id,
            "timestamp": datetime.now(UTC).isoformat(),
            "metrics": aggregate_metrics.model_dump(),
            "test_cases": [c.model_dump() for c in case_results],
        }

        report_path = self.runs_output_dir / f"{experiment_id}.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report_payload, f, indent=2)

        logger.info(
            "benchmark_run_completed",
            experiment_id=experiment_id,
            mean_recall=aggregate_metrics.mean_recall_at_k,
            groundedness=aggregate_metrics.groundedness_rate,
            report=str(report_path),
        )

        return aggregate_metrics, case_results
