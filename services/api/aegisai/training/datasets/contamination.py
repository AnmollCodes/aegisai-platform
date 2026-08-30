"""
AegisAI — Phase 8.2 TrainingOps Dataset Contamination Screening Engine

Implements the 3-stage contamination detection pipeline:
1. Normalization & Shingling: Extracts normalized prompts and builds k-shingles.
2. MinHash LSH Screening: Computes deterministic 128-permutation MinHash signatures (>= 0.80).
3. Exact Jaccard Verification: Computes exact n-gram Jaccard on candidates (>= 0.85).
Zero raw text or prompt strings are stored in diagnostic results.
"""

from __future__ import annotations

import re
from typing import Final

from aegisai.training.contracts import ContaminationDetectionResult, TrainingSampleRecord
from aegisai.training.datasets.normalizer import normalize_unicode_text

# Large Mersenne prime for linear congruential hash permutation: 2^61 - 1
MERSENNE_PRIME: Final[int] = (1 << 61) - 1

# Fixed deterministic coefficients for 128 MinHash permutations
# Generated via linear congruential recurrence to ensure 100% reproducible cross-platform hashes
_NUM_PERMUTATIONS: Final[int] = 128
_COEFF_A: Final[list[int]] = []
_COEFF_B: Final[list[int]] = []

# Deterministically populate permutation parameters
_state = 133742
for _ in range(_NUM_PERMUTATIONS):
    _state = (_state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
    a = (_state % (MERSENNE_PRIME - 1)) + 1
    _state = (_state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
    b = _state % MERSENNE_PRIME
    _COEFF_A.append(a)
    _COEFF_B.append(b)


def extract_prompt_text(sample: TrainingSampleRecord) -> str:
    """Extracts concatenated prompt / user message content from a training sample."""
    prompt_parts: list[str] = []
    for msg in sample.messages:
        if msg.role.value in ("system", "user"):
            prompt_parts.append(msg.content)
    # If no explicit user role, use first message as prompt
    if not prompt_parts and sample.messages:
        prompt_parts.append(sample.messages[0].content)
    return " ".join(prompt_parts)


def build_k_shingles(text: str, k: int = 4) -> set[int]:
    """Extracts character k-shingles and hashes them to 64-bit integers."""
    normalized = normalize_unicode_text(text).lower()
    # Also include token n-grams
    words = re.findall(r"\w+", normalized)
    shingles: set[int] = set()

    # 1. Character k-shingles
    if len(normalized) <= k:
        shingles.add(hash(normalized) & 0xFFFFFFFFFFFFFFFF)
    else:
        for i in range(len(normalized) - k + 1):
            shingle_str = normalized[i : i + k]
            # Fast 64-bit string hash
            h = 14695981039346656037
            for ch in shingle_str:
                h = ((h ^ ord(ch)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
            shingles.add(h)

    # 2. Word 2-grams
    for i in range(len(words) - 1):
        bigram = f"{words[i]} {words[i + 1]}"
        h = 14695981039346656037
        for ch in bigram:
            h = ((h ^ ord(ch)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        shingles.add(h)

    return shingles


def compute_minhash_signature(shingles: set[int]) -> list[int]:
    """Computes 128-element MinHash signature vector from shingle set."""
    if not shingles:
        return [0] * _NUM_PERMUTATIONS

    signature = [MERSENNE_PRIME] * _NUM_PERMUTATIONS
    for shingle in shingles:
        for i in range(_NUM_PERMUTATIONS):
            h_val = (_COEFF_A[i] * shingle + _COEFF_B[i]) % MERSENNE_PRIME
            if h_val < signature[i]:
                signature[i] = h_val
    return signature


def estimate_minhash_jaccard(sig_a: list[int], sig_b: list[int]) -> float:
    """Estimates Jaccard similarity between two MinHash signature vectors."""
    if len(sig_a) != len(sig_b) or not sig_a:
        return 0.0
    matches = sum(1 for a, b in zip(sig_a, sig_b, strict=False) if a == b)
    return matches / len(sig_a)


def compute_exact_jaccard(shingles_a: set[int], shingles_b: set[int]) -> float:
    """Computes exact Jaccard similarity between two sets of shingles: |A ∩ B| / |A ∪ B|."""
    if not shingles_a or not shingles_b:
        return 0.0
    intersection_len = len(shingles_a.intersection(shingles_b))
    union_len = len(shingles_a.union(shingles_b))
    return intersection_len / union_len if union_len > 0 else 0.0


class ContaminationDetector:
    """Multi-stage contamination screening engine detecting train-to-test leakage."""

    def __init__(
        self,
        candidate_threshold: float = 0.80,
        exact_jaccard_threshold: float = 0.85,
        max_candidate_comparisons: int = 50_000,
        max_violating_pairs_early_stop: int = 50,
    ) -> None:
        self.candidate_threshold = candidate_threshold
        self.exact_jaccard_threshold = exact_jaccard_threshold
        self.max_candidate_comparisons = max_candidate_comparisons
        self.max_violating_pairs_early_stop = max_violating_pairs_early_stop

    def evaluate_splits(
        self,
        train_samples: list[TrainingSampleRecord],
        test_samples: list[TrainingSampleRecord],
    ) -> ContaminationDetectionResult:
        """
        Executes the 3-stage contamination detection pipeline:
        Stage 1: Normalization and shingling of train and test prompts.
        Stage 2: MinHash candidate filtering (>= candidate_threshold).
        Stage 3: Exact Jaccard verification for candidate pairs (>= exact_jaccard_threshold).
        """
        if not train_samples or not test_samples:
            return ContaminationDetectionResult(
                is_contaminated=False,
                max_similarity=0.0,
                violating_pairs_count=0,
                evaluated_prompts_count=0,
            )

        # Stage 1: Build shingles and MinHash signatures for test prompts
        test_data: list[tuple[str, set[int], list[int]]] = []
        for sample in test_samples:
            text = extract_prompt_text(sample)
            shingles = build_k_shingles(text)
            sig = compute_minhash_signature(shingles)
            test_data.append((sample.sample_id, shingles, sig))

        # Stage 1: Build shingles and MinHash signatures for train prompts
        train_data: list[tuple[str, set[int], list[int]]] = []
        for sample in train_samples:
            text = extract_prompt_text(sample)
            shingles = build_k_shingles(text)
            sig = compute_minhash_signature(shingles)
            train_data.append((sample.sample_id, shingles, sig))

        max_exact_similarity = 0.0
        violating_pairs_count = 0
        candidate_comparisons_count = 0
        total_evaluations = len(train_data) * len(test_data)

        # Stage 2 & Stage 3: Candidate screening + Exact Jaccard verification
        for _test_id, test_shingles, test_sig in test_data:
            for _train_id, train_shingles, train_sig in train_data:
                # Stage 2: Fast MinHash screening
                est_jaccard = estimate_minhash_jaccard(test_sig, train_sig)
                if est_jaccard >= self.candidate_threshold:
                    candidate_comparisons_count += 1
                    # Stage 3: Exact Jaccard verification
                    exact_jaccard = compute_exact_jaccard(test_shingles, train_shingles)
                    if exact_jaccard > max_exact_similarity:
                        max_exact_similarity = exact_jaccard

                    if exact_jaccard >= self.exact_jaccard_threshold:
                        violating_pairs_count += 1
                        if violating_pairs_count >= self.max_violating_pairs_early_stop:
                            break

                    if candidate_comparisons_count >= self.max_candidate_comparisons:
                        break
            if (
                violating_pairs_count >= self.max_violating_pairs_early_stop
                or candidate_comparisons_count >= self.max_candidate_comparisons
            ):
                break

        is_contaminated = violating_pairs_count > 0

        return ContaminationDetectionResult(
            is_contaminated=is_contaminated,
            max_similarity=round(max_exact_similarity, 4),
            violating_pairs_count=violating_pairs_count,
            evaluated_prompts_count=total_evaluations,
        )
