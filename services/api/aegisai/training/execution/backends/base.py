"""
base.py — Shared base utilities and dataset loaders for training backends.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def load_jsonl_dataset_records(file_path: Path) -> list[dict[str, Any]]:
    """Load JSONL lines from a verified materialized dataset file."""
    records: list[dict[str, Any]] = []
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records
