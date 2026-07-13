"""Router.route(): end-to-end baseline selection, cascade planning, and error paths (SPEC §15)."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_token_router import Router
from llm_token_router.contracts.enums import ReasonCode
from llm_token_router.contracts.request import (
    CanonicalRequest,
    Requirements,
    RoutingOptions,
    TaskSpec,
)
from llm_token_router.errors import NoEligibleRouteError, QualityFloorUnmetError
from llm_token_router.outcomes import InMemoryOutcomeStore
from llm_token_router.policies import HistoricalSuccessPredictor, PriorConfig, Rule, RuleRouter
from llm_token_router.registry import load_registry

# Declared prior means per model, min_trials high so calibration stays unestablished in these tests.
_PRIORS = PriorConfig(
    overrides={
        "tiny-local-extract-v1": (2.0, 3.0),  # 0.40
        "general-local-v3": (7.0, 3.0),  # 0.70
        "code-specialist-v2": (8.0, 2.0),  # 0.80
        "standard-hosted-v4": (9.0, 1.0),  # 0.90
        "frontier-reasoning-v4": (19.0, 1.0),  # 0.95
    },
    min_trials=1000,
)


def _router(models_config: Path, rules: RuleRouter | None = None) -> Router:
    predictor = HistoricalSuccessPredictor(InMemoryOutcomeStore(), _PRIORS)
    return Router(load_registry(models_config), predictor=predictor, rules=rules)


def _request(*, floor: float = 0.55, allow_cascade: bool = True, **req: object) -> CanonicalRequest:
    return CanonicalRequest(
        request_id="r",
        task=TaskSpec(family="qa", operation="op"),
        requirements=Requirements(minimum_success_probability=floor, **req),  # type: ignore[arg-type]
        routing=RoutingOptions(allow_cascade=allow_cascade),
    )


def test_selects_cheapest_route_above_floor(models_config: Path) -> None:
    decision = _router(models_config).route(_request(floor=0.55))
    # tiny (0.40) is below the floor; general (0.70) is the cheapest survivor.
    assert decision.selected_route.initial_model_id == "general-local-v3"
    assert decision.constraints.quality_floor_satisfied is True
    assert ReasonCode.LOWEST_EXPECTED_COST_AMONG_FEASIBLE in decision.reason_codes


def test_cascade_plan_emitted_when_allowed(models_config: Path) -> None:
    decision = _router(models_config).route(_request(floor=0.55, allow_cascade=True))
    assert decision.selected_route.route_id == "cascade:general-local-v3->code-specialist-v2"
    assert decision.selected_route.fallback_route_ids == ["code-specialist-v2"]
    assert decision.predictions.escalation_probability > 0
    assert ReasonCode.CASCADE_EXPECTED_TO_MEET_QUALITY_FLOOR in decision.reason_codes


def test_direct_route_when_cascade_disallowed(models_config: Path) -> None:
    decision = _router(models_config).route(_request(floor=0.55, allow_cascade=False))
    assert decision.selected_route.route_id == "direct:general-local-v3"
    assert decision.selected_route.fallback_route_ids == []
    assert decision.predictions.escalation_probability == 0.0


def test_unmet_quality_floor_raises(models_config: Path) -> None:
    with pytest.raises(QualityFloorUnmetError) as exc:
        _router(models_config).route(_request(floor=0.99))
    assert exc.value.best_model_id == "frontier-reasoning-v4"
    assert exc.value.best_probability == pytest.approx(0.95)


def test_uncalibrated_estimate_is_flagged(models_config: Path) -> None:
    decision = _router(models_config).route(_request(floor=0.55))
    assert decision.predictions.calibration_established is False
    assert ReasonCode.CALIBRATION_NOT_ESTABLISHED in decision.reason_codes


def test_mandatory_rule_short_circuits(models_config: Path) -> None:
    rules = RuleRouter(rules=[Rule(when={"task.operation": "op"}, use="frontier-reasoning-v4")])
    decision = _router(models_config, rules=rules).route(_request(floor=0.55))
    assert decision.selected_route.initial_model_id == "frontier-reasoning-v4"
    assert ReasonCode.MANDATORY_RULE_MATCHED in decision.reason_codes


def test_no_eligible_route_raises(models_config: Path) -> None:
    with pytest.raises(NoEligibleRouteError):
        _router(models_config).route(_request(minimum_context_tokens=10_000_000))


def test_eligible_routes_and_rule_target(models_config: Path) -> None:
    rules = RuleRouter(rules=[Rule(when={"task.operation": "op"}, use="general-local-v3")])
    router = _router(models_config, rules=rules)
    assert router.eligible_routes(_request()).eligible  # non-empty
    assert router.rule_target(_request()) == "general-local-v3"
    assert _router(models_config).rule_target(_request()) is None
