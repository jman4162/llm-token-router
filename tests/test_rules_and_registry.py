"""Rule router (SPEC §14.1) and registry loader (SPEC §10)."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_token_router.contracts.enums import RiskClass
from llm_token_router.contracts.request import CanonicalRequest, TaskSpec
from llm_token_router.policies import Rule, RuleRouter
from llm_token_router.registry import load_registry


def _request(operation: str, risk: RiskClass) -> CanonicalRequest:
    return CanonicalRequest(
        request_id="r", task=TaskSpec(family="f", operation=operation, risk_class=risk)
    )


def test_first_matching_rule_wins() -> None:
    router = RuleRouter(
        rules=[
            Rule(when={"task.operation": "extraction", "risk_class": "low"}, use="tiny"),
            Rule(when={"risk_class": "high"}, use="strong"),
        ]
    )
    assert router.match(_request("extraction", RiskClass.LOW)) == "tiny"
    assert router.match(_request("anything", RiskClass.HIGH)) == "strong"
    assert router.match(_request("extraction", RiskClass.MEDIUM)) is None


def test_unknown_rule_key_raises() -> None:
    router = RuleRouter(rules=[Rule(when={"nope": "x"}, use="m")])
    with pytest.raises(ValueError):
        router.match(_request("op", RiskClass.LOW))


def test_registry_loads_example_pool(models_config: Path) -> None:
    registry = load_registry(models_config)
    assert len(registry) == 5
    assert len(registry.enabled_models()) == 5
    assert registry.get("frontier-reasoning-v4").limits.context_tokens == 200000


def test_registry_rejects_duplicate_ids(tmp_path: Path) -> None:
    doc = tmp_path / "dup.yaml"
    doc.write_text(
        "models:\n"
        "  - {id: a, family: f, provider: p, limits: {context_tokens: 1, maximum_output_tokens: 1},"
        " economics: {input_usd_per_million_tokens: 1, output_usd_per_million_tokens: 1}}\n"
        "  - {id: a, family: f, provider: p, limits: {context_tokens: 1, maximum_output_tokens: 1},"
        " economics: {input_usd_per_million_tokens: 1, output_usd_per_million_tokens: 1}}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_registry(doc)
