"""Router facade: capability filtering works; full selection raises until implemented."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_token_router import Router
from llm_token_router.contracts.request import (
    CanonicalRequest,
    Requirements,
    TaskSpec,
)
from llm_token_router.errors import NoEligibleRouteError
from llm_token_router.policies import Rule, RuleRouter
from llm_token_router.registry import load_registry


def _request(**req: object) -> CanonicalRequest:
    return CanonicalRequest(
        request_id="r",
        task=TaskSpec(family="f", operation="op"),
        requirements=Requirements(**req),  # type: ignore[arg-type]
    )


def test_eligible_routes_returns_filter_result(models_config: Path) -> None:
    router = Router(load_registry(models_config))
    result = router.eligible_routes(_request(minimum_context_tokens=70000))
    assert result.eligible_ids == ["standard-hosted-v4", "frontier-reasoning-v4"]


def test_route_raises_not_implemented_when_candidates_exist(models_config: Path) -> None:
    router = Router(load_registry(models_config))
    with pytest.raises(NotImplementedError):
        router.route(_request())


def test_route_raises_no_eligible_route_when_all_filtered(models_config: Path) -> None:
    router = Router(load_registry(models_config))
    # No model has this much context, so the eligible set is empty.
    with pytest.raises(NoEligibleRouteError):
        router.route(_request(minimum_context_tokens=10_000_000))


def test_rule_target(models_config: Path) -> None:
    rules = RuleRouter(rules=[Rule(when={"task.operation": "op"}, use="general-local-v3")])
    router = Router(load_registry(models_config), rules=rules)
    assert router.rule_target(_request()) == "general-local-v3"
    assert Router(load_registry(models_config)).rule_target(_request()) is None
