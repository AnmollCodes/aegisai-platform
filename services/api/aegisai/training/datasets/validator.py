"""
AegisAI — Phase 8.2 TrainingOps Dataset Validator Pipeline

Coordinates the complete end-to-end dataset ingestion and validation pipeline:
1. Ingestion Bounds & Streaming UTF-8 JSONL Parsing
2. Strict Schema & Role Transition Validation
3. Canonical Unicode NFKC Normalization & Zero-Width Obfuscation Stripping
4. Model Control-Delimiter (Special-Token) Injection Guard
5. Reused DLP Subsystem Secret, Credential, and PII Screening
6. Duplicate Sample Detection
7. Partition Split Invariant Validation & Statistics Calculation
8. 3-Stage MinHash + Exact Jaccard Contamination Screening
9. Deterministic Dual-Hashing (content_identity_sha256 & materialization_sha256)
10. Immutable DatasetVersion & Validation Diagnostics Generation
Zero raw secrets or sensitive prompt strings are logged or persisted.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import IO
from uuid import UUID

from aegisai.guardrails.detectors.base import DLPDetector
from aegisai.guardrails.detectors.credentials import CredentialDetector
from aegisai.guardrails.detectors.pii import PIIDetector
from aegisai.guardrails.detectors.secrets import SecretDetector
from aegisai.guardrails.enums import SubjectType
from aegisai.training.contracts import (
    DatasetValidationIssue,
    DatasetValidationResult,
    TrainingDatasetVersionRecord,
    TrainingMessage,
    TrainingSampleRecord,
)
from aegisai.training.datasets.config import DatasetIngestionConfig
from aegisai.training.datasets.contamination import ContaminationDetector
from aegisai.training.datasets.hasher import DatasetHasher
from aegisai.training.datasets.normalizer import (
    contains_zero_width_characters,
    find_special_token_collisions,
    normalize_unicode_text,
)
from aegisai.training.datasets.split import DatasetSplitValidator
from aegisai.training.enums import DatasetStatus, MessageRole
from aegisai.training.errors import (
    DatasetContaminatedError,
    DatasetValidationError,
)


class DatasetValidator:
    """Production dataset validator transforming untrusted JSONL into DatasetVersion."""

    def __init__(
        self,
        config: DatasetIngestionConfig | None = None,
        dlp_detectors: list[DLPDetector] | None = None,
    ) -> None:
        self.config = config or DatasetIngestionConfig()
        self.dlp_detectors = dlp_detectors or [
            SecretDetector(),
            CredentialDetector(),
            PIIDetector(),
        ]
        self.split_validator = DatasetSplitValidator(self.config)
        self.contamination_detector = ContaminationDetector(
            candidate_threshold=self.config.contamination_candidate_threshold,
            exact_jaccard_threshold=self.config.contamination_exact_jaccard_threshold,
        )

    def validate_stream(
        self,
        stream: IO[bytes] | bytes | str,
        dataset_id: str,
        version: str,
        tenant_id: UUID,
        *,
        storage_uri: str = "",
        raise_on_error: bool = False,
    ) -> tuple[DatasetValidationResult, TrainingDatasetVersionRecord]:
        """
        Validates raw JSONL bytes/string and produces validation results and version record.
        """
        issues: list[DatasetValidationIssue] = []

        # 1. Byte and length bounds check
        if isinstance(stream, (str, Path, os.PathLike)) and os.path.exists(str(stream)):
            with open(str(stream), "rb") as stream_fp:
                raw_bytes = stream_fp.read()
        elif isinstance(stream, str):
            raw_bytes = stream.encode("utf-8")
        elif isinstance(stream, bytes):
            raw_bytes = stream
        else:
            raw_bytes = stream.read()

        if len(raw_bytes) > self.config.max_dataset_bytes:
            issues.append(
                DatasetValidationIssue(
                    issue_type="SCHEMA_ERROR",
                    message=(
                        f"Dataset payload size ({len(raw_bytes)} bytes) exceeds maximum limit "
                        f"of {self.config.max_dataset_bytes} bytes."
                    ),
                    severity="ERROR",
                )
            )
            return self._build_rejected_result(
                dataset_id, version, tenant_id, storage_uri, issues, raise_on_error
            )

        # 2. Line-by-line streaming parse
        try:
            text_content = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            issues.append(
                DatasetValidationIssue(
                    issue_type="UNICODE_ERROR",
                    message=f"Dataset file is not valid UTF-8 encoding: {exc}",
                    severity="ERROR",
                )
            )
            return self._build_rejected_result(
                dataset_id, version, tenant_id, storage_uri, issues, raise_on_error
            )

        lines = text_content.splitlines()
        if len(lines) > self.config.max_samples_count:
            issues.append(
                DatasetValidationIssue(
                    issue_type="SCHEMA_ERROR",
                    message=(
                        f"Dataset sample count ({len(lines)}) exceeds maximum allowed "
                        f"({self.config.max_samples_count})."
                    ),
                    severity="ERROR",
                )
            )
            return self._build_rejected_result(
                dataset_id, version, tenant_id, storage_uri, issues, raise_on_error
            )

        parsed_samples: list[TrainingSampleRecord] = []
        sample_hashes: set[str] = set()

        for line_idx, line in enumerate(lines, start=1):
            stripped_line = line.strip()
            if not stripped_line:
                continue  # Skip blank lines cleanly

            if len(stripped_line.encode("utf-8")) > self.config.max_sample_bytes:
                issues.append(
                    DatasetValidationIssue(
                        issue_type="SCHEMA_ERROR",
                        line_number=line_idx,
                        message=(
                            f"Line {line_idx} exceeds maximum sample size of "
                            f"{self.config.max_sample_bytes} bytes."
                        ),
                        severity="ERROR",
                    )
                )
                continue

            try:
                raw_json = json.loads(stripped_line)
            except json.JSONDecodeError as err:
                issues.append(
                    DatasetValidationIssue(
                        issue_type="SCHEMA_ERROR",
                        line_number=line_idx,
                        message=f"Malformed JSON syntax on line {line_idx}: {err.msg}",
                        severity="ERROR",
                    )
                )
                continue

            # 3. Schema & Structure Validation
            if not isinstance(raw_json, dict):
                issues.append(
                    DatasetValidationIssue(
                        issue_type="SCHEMA_ERROR",
                        line_number=line_idx,
                        message=f"Record on line {line_idx} must be a JSON object.",
                        severity="ERROR",
                    )
                )
                continue

            sample_id = raw_json.get("sample_id")
            if not sample_id or not isinstance(sample_id, str):
                sample_id = f"sample_{line_idx:06d}"

            raw_messages = raw_json.get("messages")
            if not isinstance(raw_messages, list) or len(raw_messages) < 2:
                issues.append(
                    DatasetValidationIssue(
                        issue_type="SCHEMA_ERROR",
                        line_number=line_idx,
                        sample_id=sample_id,
                        message="Sample must contain at least 2 chat messages in 'messages' array.",
                        severity="ERROR",
                    )
                )
                continue

            # 4. Message content validation, normalization, and security screening
            valid_sample_messages: list[TrainingMessage] = []
            sample_has_error = False

            for msg_idx, msg in enumerate(raw_messages):
                if not isinstance(msg, dict):
                    issues.append(
                        DatasetValidationIssue(
                            issue_type="SCHEMA_ERROR",
                            line_number=line_idx,
                            sample_id=sample_id,
                            message=f"Message {msg_idx} on line {line_idx} must be an object.",
                            severity="ERROR",
                        )
                    )
                    sample_has_error = True
                    break

                role_str = msg.get("role")
                if not isinstance(role_str, str):
                    issues.append(
                        DatasetValidationIssue(
                            issue_type="SCHEMA_ERROR",
                            line_number=line_idx,
                            sample_id=sample_id,
                            message=f"Missing or non-string role '{role_str}' at index {msg_idx}.",
                            severity="ERROR",
                        )
                    )
                    sample_has_error = True
                    break

                try:
                    role = MessageRole(role_str)
                except ValueError:
                    issues.append(
                        DatasetValidationIssue(
                            issue_type="SCHEMA_ERROR",
                            line_number=line_idx,
                            sample_id=sample_id,
                            message=f"Invalid message role '{role_str}' at index {msg_idx}.",
                            severity="ERROR",
                        )
                    )
                    sample_has_error = True
                    break

                raw_content = msg.get("content")
                if not isinstance(raw_content, str) or not raw_content.strip():
                    issues.append(
                        DatasetValidationIssue(
                            issue_type="SCHEMA_ERROR",
                            line_number=line_idx,
                            sample_id=sample_id,
                            message=f"Message content at {msg_idx} must be a non-empty string.",
                            severity="ERROR",
                        )
                    )
                    sample_has_error = True
                    break

                if len(raw_content) > self.config.max_message_chars:
                    issues.append(
                        DatasetValidationIssue(
                            issue_type="SCHEMA_ERROR",
                            line_number=line_idx,
                            sample_id=sample_id,
                            message=(
                                f"Message content at index {msg_idx} exceeds maximum length of "
                                f"{self.config.max_message_chars} characters."
                            ),
                            severity="ERROR",
                        )
                    )
                    sample_has_error = True
                    break

                # 5. Unicode NFKC Normalization & Zero-width check
                if self.config.reject_zero_width_characters and contains_zero_width_characters(
                    raw_content
                ):
                    issues.append(
                        DatasetValidationIssue(
                            issue_type="UNICODE_ERROR",
                            line_number=line_idx,
                            sample_id=sample_id,
                            message=f"Zero-width obfuscation detected in message {msg_idx}.",
                            severity="ERROR",
                        )
                    )
                    sample_has_error = True
                    break

                normalized_content = normalize_unicode_text(
                    raw_content, strip_zero_width=self.config.reject_zero_width_characters
                )

                # 6. Special Token Delimiter Injection Screening
                if self.config.special_token_screening_enabled:
                    dangerous_tokens = find_special_token_collisions(normalized_content)
                    if dangerous_tokens:
                        issues.append(
                            DatasetValidationIssue(
                                issue_type="SPECIAL_TOKEN_COLLISION",
                                line_number=line_idx,
                                sample_id=sample_id,
                                message=(
                                    f"Forbidden special control token(s) {dangerous_tokens} "
                                    f"detected in message {msg_idx}."
                                ),
                                severity="ERROR",
                            )
                        )
                        sample_has_error = True
                        break

                # 7. DLP / Secret & PII Scanning (Reusing existing AegisAI DLP Subsystem)
                if self.config.dlp_enabled:
                    for detector in self.dlp_detectors:
                        findings = detector.detect(
                            normalized_content, subject_type=SubjectType.REQUEST
                        )
                        for f in findings:
                            issues.append(
                                DatasetValidationIssue(
                                    issue_type="DLP_VIOLATION",
                                    line_number=line_idx,
                                    sample_id=sample_id,
                                    message=(
                                        f"Sensitive data violation: {f.finding_type.value} "
                                        f"(Category: {f.finding_type.category.value}, "
                                        f"Hash: {f.value_hash[:16]}...)"
                                    ),
                                    severity="ERROR",
                                )
                            )
                            sample_has_error = True

                valid_sample_messages.append(TrainingMessage(role=role, content=normalized_content))

            if sample_has_error:
                continue

            sample_record = TrainingSampleRecord(
                sample_id=sample_id,
                messages=valid_sample_messages,
            )

            # 8. Duplicate Sample Check
            s_hash = DatasetHasher.hash_messages_content(valid_sample_messages)
            if s_hash in sample_hashes:
                issues.append(
                    DatasetValidationIssue(
                        issue_type="SCHEMA_ERROR",
                        line_number=line_idx,
                        sample_id=sample_id,
                        message=f"Duplicate sample content detected on line {line_idx}.",
                        severity="ERROR",
                    )
                )
                continue

            sample_hashes.add(s_hash)
            parsed_samples.append(sample_record)

        # 9. Minimum samples check
        if len(parsed_samples) < self.config.min_samples_count:
            issues.append(
                DatasetValidationIssue(
                    issue_type="SCHEMA_ERROR",
                    message=(
                        f"Dataset has {len(parsed_samples)} valid samples, minimum required is "
                        f"{self.config.min_samples_count}."
                    ),
                    severity="ERROR",
                )
            )

        # 10. Split Partitioning & Split Validation
        train_samples, val_samples, test_samples = self.split_validator.partition_samples(
            parsed_samples
        )
        split_stats, split_issues = self.split_validator.validate_and_compute_statistics(
            train_samples, val_samples, test_samples
        )
        issues.extend(split_issues)

        # 11. Contamination Screening
        contam_result = self.contamination_detector.evaluate_splits(train_samples, test_samples)
        if contam_result.is_contaminated:
            issues.append(
                DatasetValidationIssue(
                    issue_type="CONTAMINATION",
                    message=(
                        f"Dataset contamination detected between train and test splits. "
                        f"Max exact Jaccard similarity {contam_result.max_similarity} >= "
                        f"{self.config.contamination_exact_jaccard_threshold}."
                    ),
                    severity="ERROR",
                )
            )

        # 12. Compute Cryptographic Dual-Hashes
        content_id_hash = DatasetHasher.compute_content_identity_hash(parsed_samples)
        materialization_hash = DatasetHasher.compute_materialization_hash(parsed_samples)

        manifest_metadata = {
            "dataset_id": dataset_id,
            "version": version,
            "tenant_id": str(tenant_id),
            "sample_count": len(parsed_samples),
            "content_identity_sha256": content_id_hash,
            "materialization_sha256": materialization_hash,
            "train_count": split_stats.train_count,
            "validation_count": split_stats.validation_count,
            "test_count": split_stats.test_count,
        }
        manifest_hash = DatasetHasher.compute_manifest_hash(manifest_metadata)

        has_errors = any(i.severity == "ERROR" for i in issues)
        is_valid = not has_errors

        validation_result = DatasetValidationResult(
            is_valid=is_valid,
            content_identity_sha256=content_id_hash if is_valid else None,
            materialization_sha256=materialization_hash if is_valid else None,
            manifest_sha256=manifest_hash if is_valid else None,
            statistics=split_stats,
            contamination=contam_result,
            issues=issues,
        )

        version_record = TrainingDatasetVersionRecord(
            dataset_id=dataset_id,
            version=version,
            tenant_id=tenant_id,
            format="chat_messages",
            content_identity_sha256=content_id_hash if is_valid else "0" * 64,
            materialization_sha256=materialization_hash if is_valid else "0" * 64,
            manifest_sha256=manifest_hash if is_valid else "0" * 64,
            sample_count=split_stats.total_samples,
            train_count=split_stats.train_count,
            validation_count=split_stats.validation_count,
            test_count=split_stats.test_count,
            storage_uri=storage_uri
            or f"s3://aegisai/tenants/{tenant_id}/datasets/{dataset_id}/{version}.jsonl",
            status=DatasetStatus.APPROVED if is_valid else DatasetStatus.REJECTED,
            created_at=datetime.now(UTC),
            approved_at=datetime.now(UTC) if is_valid else None,
        )

        if raise_on_error and not is_valid:
            if any(i.issue_type == "CONTAMINATION" for i in issues):
                raise DatasetContaminatedError(
                    f"Dataset {dataset_id}:{version} failed validation due to split contamination.",
                    details={"issues_count": len(issues)},
                )
            raise DatasetValidationError(
                f"Dataset {dataset_id}:{version} failed validation checks.",
                details={"issues_count": len(issues)},
            )

        return validation_result, version_record

    def _build_rejected_result(
        self,
        dataset_id: str,
        version: str,
        tenant_id: UUID,
        storage_uri: str,
        issues: list[DatasetValidationIssue],
        raise_on_error: bool,
    ) -> tuple[DatasetValidationResult, TrainingDatasetVersionRecord]:
        """Helper building a rejected result for fast-fail pre-flight errors."""
        res = DatasetValidationResult(
            is_valid=False,
            content_identity_sha256=None,
            materialization_sha256=None,
            manifest_sha256=None,
            statistics=None,
            contamination=None,
            issues=issues,
        )
        rec = TrainingDatasetVersionRecord(
            dataset_id=dataset_id,
            version=version,
            tenant_id=tenant_id,
            format="chat_messages",
            content_identity_sha256="0" * 64,
            materialization_sha256="0" * 64,
            manifest_sha256="0" * 64,
            sample_count=0,
            train_count=0,
            validation_count=0,
            test_count=0,
            storage_uri=storage_uri,
            status=DatasetStatus.REJECTED,
            created_at=datetime.now(UTC),
        )
        if raise_on_error:
            raise DatasetValidationError(
                f"Dataset {dataset_id}:{version} failed validation.",
                details={"issues_count": len(issues)},
            )
        return res, rec
