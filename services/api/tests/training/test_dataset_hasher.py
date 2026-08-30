"""
AegisAI — Unit & Invariant Tests for DatasetHasher

Verifies:
1. content_identity_sha256 order-invariance
2. materialization_sha256 order-sensitivity
3. Single-sample alteration hash sensitivity
4. Manifest hash sensitivity
5. Stream hashing repeatability
"""

from __future__ import annotations

import uuid

from aegisai.training.contracts import MessageRole, TrainingMessage, TrainingSampleRecord
from aegisai.training.datasets.hasher import DatasetHasher


def create_sample(sample_id: str, prompt: str, response: str) -> TrainingSampleRecord:
    """Helper creating a sample record."""
    return TrainingSampleRecord(
        sample_id=sample_id,
        messages=[
            TrainingMessage(role=MessageRole.USER, content=prompt),
            TrainingMessage(role=MessageRole.ASSISTANT, content=response),
        ],
    )


def test_content_identity_hash_order_invariance() -> None:
    """Proves that swapping sample ordering does NOT change content_identity_sha256."""
    s1 = create_sample("s1", "What is the speed of light?", "Approximately 299,792,458 m/s.")
    s2 = create_sample("s2", "Explain gravity.", "Gravity is a fundamental interaction.")
    s3 = create_sample(
        "s3", "Write a binary search in Python.", "def binary_search(arr, target): ..."
    )

    list_abc = [s1, s2, s3]
    list_cba = [s3, s2, s1]
    list_bac = [s2, s1, s3]

    hash_abc = DatasetHasher.compute_content_identity_hash(list_abc)
    hash_cba = DatasetHasher.compute_content_identity_hash(list_cba)
    hash_bac = DatasetHasher.compute_content_identity_hash(list_bac)

    assert len(hash_abc) == 64
    assert hash_abc == hash_cba
    assert hash_abc == hash_bac


def test_materialization_hash_order_sensitivity() -> None:
    """Proves that swapping sample ordering DOES change materialization_sha256."""
    s1 = create_sample("s1", "What is the speed of light?", "Approximately 299,792,458 m/s.")
    s2 = create_sample("s2", "Explain gravity.", "Gravity is a fundamental interaction.")

    list_ab = [s1, s2]
    list_ba = [s2, s1]

    hash_ab = DatasetHasher.compute_materialization_hash(list_ab)
    hash_ba = DatasetHasher.compute_materialization_hash(list_ba)

    assert len(hash_ab) == 64
    assert len(hash_ba) == 64
    assert hash_ab != hash_ba


def test_content_alteration_sensitivity() -> None:
    """Proves that modifying a single character changes both content and materialization hashes."""
    s1 = create_sample("s1", "What is the speed of light?", "Approximately 299,792,458 m/s.")
    s2 = create_sample("s2", "Explain gravity.", "Gravity is a fundamental interaction.")
    s2_modified = create_sample("s2", "Explain gravity.", "Gravity is a fundamental force.")

    list_orig = [s1, s2]
    list_mod = [s1, s2_modified]

    content_orig = DatasetHasher.compute_content_identity_hash(list_orig)
    content_mod = DatasetHasher.compute_content_identity_hash(list_mod)
    assert content_orig != content_mod

    mat_orig = DatasetHasher.compute_materialization_hash(list_orig)
    mat_mod = DatasetHasher.compute_materialization_hash(list_mod)
    assert mat_orig != mat_mod


def test_manifest_hash_sensitivity() -> None:
    """Proves that changing manifest metadata alters the manifest_sha256."""
    meta1 = {
        "dataset_id": "dataset-1",
        "version": "v1.0.0",
        "tenant_id": str(uuid.uuid4()),
        "sample_count": 100,
        "content_identity_sha256": "a" * 64,
    }
    meta2 = dict(meta1)
    meta2["sample_count"] = 101

    h1 = DatasetHasher.compute_manifest_hash(meta1)
    h2 = DatasetHasher.compute_manifest_hash(meta2)
    assert h1 != h2


def test_stream_hashing_consistency() -> None:
    """Proves that streaming chunked bytes yields identical hash to monolithic bytes."""
    payload = b"Hello AegisAI streaming dataset validation.\nSecond line.\n"
    chunks = [payload[:10], payload[10:25], payload[25:]]

    stream_hash = DatasetHasher.hash_bytes_stream(chunks)
    direct_hash = DatasetHasher.hash_bytes_stream([payload])

    assert stream_hash == direct_hash
    assert len(stream_hash) == 64
