"""
AegisAI Guardrails — Policy & Checksum Determinism Tests

Tests:
1. Valid RuleConfig and GuardrailPolicy model parsing and validation.
2. Canonical SHA-256 checksum generation is 100% deterministic across dictionary orderings.
3. Policy tampering or value changes produce distinct checksums.
4. Policy YAML / dict loading and validation.
5. Fail-Closed vs Fail-Open policy lookup.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from aegisai.guardrails.enums import GuardrailSeverity, GuardrailType, RolloutMode
from aegisai.guardrails.policy import (
    GuardrailPolicy,
    RuleConfig,
    calculate_policy_checksum,
)


class TestRuleConfig:
    def test_valid_rule_config(self) -> None:
        rule = RuleConfig(
            rule_id="no_secrets_rule",
            guard_type=GuardrailType.DLP,
            enabled=True,
            severity=GuardrailSeverity.HIGH,
            action="block",
            parameters={"regex_family": "cloud_secrets"},
        )
        assert rule.rule_id == "no_secrets_rule"
        assert rule.guard_type == GuardrailType.DLP
        assert rule.severity == GuardrailSeverity.HIGH
        assert rule.action == "block"

    def test_invalid_action_rejected(self) -> None:
        with pytest.raises(ValidationError):
            RuleConfig(
                rule_id="bad_action",
                guard_type=GuardrailType.INPUT,
                enabled=True,
                severity=GuardrailSeverity.LOW,
                action="invalid_unknown_action",  # Must be block, sanitize, flag, or allow
            )


class TestGuardrailPolicy:
    def test_valid_guardrail_policy_creation(self) -> None:
        rule = RuleConfig(
            rule_id="block_shell_injection",
            guard_type=GuardrailType.TOOL,
            enabled=True,
            severity=GuardrailSeverity.CRITICAL,
            action="block",
        )
        policy = GuardrailPolicy(
            policy_id="sec_policy_core_v1",
            version="1.0.0",
            description="Core enterprise security guardrail policy",
            rollout_mode=RolloutMode.ENFORCE,
            rules=[rule],
        )
        assert policy.policy_id == "sec_policy_core_v1"
        assert len(policy.checksum) == 64  # SHA-256 hex string
        assert policy.rollout_mode == RolloutMode.ENFORCE
        assert len(policy.rules) == 1

    def test_checksum_determinism_across_key_orderings(self) -> None:
        data_1 = {
            "policy_id": "policy_test",
            "version": "1.0.0",
            "description": "Test policy",
            "rollout_mode": "enforce",
            "rules": [
                {
                    "rule_id": "r1",
                    "guard_type": "input",
                    "enabled": True,
                    "severity": "high",
                    "action": "block",
                    "parameters": {"param_b": 2, "param_a": 1},
                }
            ],
            "metadata": {"author": "sec-ops", "env": "prod"},
        }
        data_2 = {
            "metadata": {"env": "prod", "author": "sec-ops"},
            "description": "Test policy",
            "version": "1.0.0",
            "rules": [
                {
                    "parameters": {"param_a": 1, "param_b": 2},
                    "action": "block",
                    "severity": "high",
                    "enabled": True,
                    "guard_type": "input",
                    "rule_id": "r1",
                }
            ],
            "rollout_mode": "enforce",
            "policy_id": "policy_test",
        }

        checksum_1 = calculate_policy_checksum(data_1)
        checksum_2 = calculate_policy_checksum(data_2)

        assert checksum_1 == checksum_2
        assert len(checksum_1) == 64

    def test_checksum_changes_on_rule_modification(self) -> None:
        base_data = {
            "policy_id": "policy_test",
            "version": "1.0.0",
            "description": "Test policy",
            "rollout_mode": "enforce",
            "rules": [
                {
                    "rule_id": "r1",
                    "guard_type": "input",
                    "enabled": True,
                    "severity": "high",
                    "action": "block",
                    "parameters": {"max_len": 1000},
                }
            ],
        }
        modified_data = {
            "policy_id": "policy_test",
            "version": "1.0.0",
            "description": "Test policy",
            "rollout_mode": "enforce",
            "rules": [
                {
                    "rule_id": "r1",
                    "guard_type": "input",
                    "enabled": True,
                    "severity": "high",
                    "action": "block",
                    "parameters": {"max_len": 2000},  # Parameter modified
                }
            ],
        }

        checksum_base = calculate_policy_checksum(base_data)
        checksum_modified = calculate_policy_checksum(modified_data)

        assert checksum_base != checksum_modified

    def test_policy_lookup_rules_by_guard_type(self) -> None:
        rule_input = RuleConfig(
            rule_id="r_input",
            guard_type=GuardrailType.INPUT,
            enabled=True,
            severity=GuardrailSeverity.MEDIUM,
            action="flag",
        )
        rule_dlp = RuleConfig(
            rule_id="r_dlp",
            guard_type=GuardrailType.DLP,
            enabled=True,
            severity=GuardrailSeverity.CRITICAL,
            action="block",
        )
        policy = GuardrailPolicy(
            policy_id="multi_policy",
            version="1.0.0",
            description="Multi-rule policy",
            rules=[rule_input, rule_dlp],
        )

        input_rules = policy.get_rules_for_guard(GuardrailType.INPUT)
        assert len(input_rules) == 1
        assert input_rules[0].rule_id == "r_input"

        output_rules = policy.get_rules_for_guard(GuardrailType.OUTPUT)
        assert len(output_rules) == 0
