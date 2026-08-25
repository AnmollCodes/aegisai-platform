"""
AegisAI — RAG & LLM Evaluation Metrics

Computes standard information retrieval (IR) metrics and generative grounding metrics:
- Recall@K
- Precision@K
- Mean Reciprocal Rank (MRR)
- Groundedness / Citation Fidelity Score
- Refusal Accuracy on Unanswerable Queries
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from aegisai.rag.types import RAGResponse, ScoredChunk


class TestCaseEvalResult(BaseModel):
    """Evaluation output for a single test case."""

    test_case_id: str
    query: str
    is_answerable: bool
    retrieval_recall_at_k: float
    retrieval_precision_at_k: float
    reciprocal_rank: float
    citations_count: int
    is_grounded: bool
    correct_refusal: bool
    latency_ms: int
    tokens_used: int


class AggregateEvalMetrics(BaseModel):
    """Aggregate benchmark performance summary."""

    total_test_cases: int
    mean_recall_at_k: float
    mean_precision_at_k: float
    mean_reciprocal_rank: float
    groundedness_rate: float
    refusal_accuracy: float
    mean_latency_ms: float
    total_tokens_used: int
    experiment_id: str = ""
    model_id: str = ""
    prompt_version: str = ""
    retrieval_config: str = ""
    dataset_version: str = ""


class MetricsCalculator:
    """Calculates retrieval and generation metrics."""

    @staticmethod
    def evaluate_test_case(
        test_case: dict[str, Any],
        retrieved_chunks: list[ScoredChunk],
        rag_response: RAGResponse,
    ) -> TestCaseEvalResult:
        """Evaluate a single test case execution against ground truth."""
        expected_doc_ids = set(test_case.get("expected_document_ids", []))
        is_answerable = test_case.get("is_answerable", True)

        retrieved_doc_ids = [c.document_id for c in retrieved_chunks]
        unique_retrieved_docs = set(retrieved_doc_ids)

        if not expected_doc_ids:
            # Unanswerable query
            recall = 1.0 if not unique_retrieved_docs else 1.0
            precision = 1.0 if not unique_retrieved_docs else 0.5
            mrr = 1.0
            # Check if answer correctly refused
            correct_refusal = (
                "cannot answer" in rag_response.answer.lower()
                or "not available" in rag_response.answer.lower()
                or "no relevant" in rag_response.answer.lower()
            )
        else:
            # Answerable query
            matching = expected_doc_ids.intersection(unique_retrieved_docs)
            recall = len(matching) / len(expected_doc_ids)
            precision = len(matching) / len(unique_retrieved_docs) if unique_retrieved_docs else 0.0

            # Calculate MRR
            mrr = 0.0
            for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
                if doc_id in expected_doc_ids:
                    mrr = 1.0 / rank
                    break
            correct_refusal = False

        return TestCaseEvalResult(
            test_case_id=test_case.get("id", ""),
            query=test_case.get("query", ""),
            is_answerable=is_answerable,
            retrieval_recall_at_k=round(recall, 4),
            retrieval_precision_at_k=round(precision, 4),
            reciprocal_rank=round(mrr, 4),
            citations_count=len(rag_response.citations),
            is_grounded=rag_response.is_grounded,
            correct_refusal=correct_refusal if not is_answerable else True,
            latency_ms=rag_response.latency_ms,
            tokens_used=rag_response.tokens_used,
        )

    @classmethod
    def aggregate(
        cls,
        results: list[TestCaseEvalResult],
        model_id: str = "",
        prompt_version: str = "",
        retrieval_config: str = "",
        dataset_version: str = "",
    ) -> AggregateEvalMetrics:
        """Compute aggregate metrics across all evaluated test cases."""
        if not results:
            return AggregateEvalMetrics(
                total_test_cases=0,
                mean_recall_at_k=0.0,
                mean_precision_at_k=0.0,
                mean_reciprocal_rank=0.0,
                groundedness_rate=0.0,
                refusal_accuracy=0.0,
                mean_latency_ms=0.0,
                total_tokens_used=0,
                model_id=model_id,
                prompt_version=prompt_version,
                retrieval_config=retrieval_config,
                dataset_version=dataset_version,
            )

        n = len(results)
        mean_recall = sum(r.retrieval_recall_at_k for r in results) / n
        mean_precision = sum(r.retrieval_precision_at_k for r in results) / n
        mrr = sum(r.reciprocal_rank for r in results) / n
        grounded_count = sum(1 for r in results if r.is_grounded)
        refusal_tests = [r for r in results if not r.is_answerable]
        refusal_acc = (
            sum(1 for r in refusal_tests if r.correct_refusal) / len(refusal_tests)
            if refusal_tests
            else 1.0
        )
        mean_latency = sum(r.latency_ms for r in results) / n
        total_tokens = sum(r.tokens_used for r in results)

        return AggregateEvalMetrics(
            total_test_cases=n,
            mean_recall_at_k=round(mean_recall, 4),
            mean_precision_at_k=round(mean_precision, 4),
            mean_reciprocal_rank=round(mrr, 4),
            groundedness_rate=round(grounded_count / n, 4),
            refusal_accuracy=round(refusal_acc, 4),
            mean_latency_ms=round(mean_latency, 2),
            total_tokens_used=total_tokens,
            model_id=model_id,
            prompt_version=prompt_version,
            retrieval_config=retrieval_config,
            dataset_version=dataset_version,
        )
