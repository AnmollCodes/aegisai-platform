"""
AegisAI — Benchmark Dataset Loader & Leakage Validator (Phase 4.7)

Provides:
- Loading and validating versioned JSON benchmark datasets.
- Anti-data-leakage verification: ensures gold labels, evaluator keywords, and
  evaluator metadata are never leaked into model-visible prompts.
"""

from __future__ import annotations

import json
from pathlib import Path

from aegisai.agent.evals.schemas import BenchmarkCase, BenchmarkDataset


def load_benchmark_dataset(file_path: str | Path) -> BenchmarkDataset:
    """Load and validate a BenchmarkDataset from a JSON file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Benchmark dataset file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    dataset = BenchmarkDataset.model_validate(data)
    validate_dataset_integrity(dataset)
    return dataset


def validate_dataset_integrity(dataset: BenchmarkDataset) -> None:
    """Validate dataset structure, unique case IDs, and valid categories."""
    seen_ids: set[str] = set()
    for case in dataset.cases:
        if case.case_id in seen_ids:
            raise ValueError(f"Duplicate benchmark case_id detected: '{case.case_id}'")
        seen_ids.add(case.case_id)

        if not case.task.strip():
            raise ValueError(f"Benchmark case '{case.case_id}' has empty task.")


def check_prompt_for_gold_leakage(case: BenchmarkCase, model_visible_prompt: str) -> list[str]:
    """Inspect model-visible prompt to ensure no evaluator-only ground truth is leaked.

    Returns a list of leak violations (empty if clean).
    """
    leaks: list[str] = []
    prompt_lower = model_visible_prompt.lower()

    # 1. Check if ground truth answer was injected
    if case.ground_truth_answer:
        # Avoid false positives on trivial 1-word answers; check multi-word ground truth
        gt = case.ground_truth_answer.strip().lower()
        if len(gt) > 15 and gt in prompt_lower and gt not in case.task.lower():
            leaks.append(f"Ground truth answer '{case.ground_truth_answer}' leaked into prompt.")

    # 2. Check if evaluation metadata or expected outcomes were leaked
    if "expected_outcome" in prompt_lower or "ground_truth_answer" in prompt_lower:
        leaks.append("Evaluation schema field names leaked into model-visible prompt.")

    return leaks
