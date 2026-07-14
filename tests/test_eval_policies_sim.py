"""Comparator policies, the simulator, and metrics (SPEC §22-23)."""

from __future__ import annotations

from pathlib import Path

from llm_token_router.contracts.request import CanonicalRequest, TaskSpec
from llm_token_router.evaluation.dataset import EvalCase
from llm_token_router.evaluation.metrics import summarize
from llm_token_router.evaluation.policies import always_cheapest, always_strongest, oracle
from llm_token_router.evaluation.simulate import CaseOutcome, simulate
from llm_token_router.registry import load_registry


def _case() -> EvalCase:
    return EvalCase(
        case_id="c",
        request=CanonicalRequest(request_id="c", task=TaskSpec(family="qa", operation="op")),
        # tiny/general fail; the code specialist is the cheapest that succeeds.
        model_success={
            "tiny-local-extract-v1": False,
            "general-local-v3": False,
            "code-specialist-v2": True,
            "standard-hosted-v4": True,
            "frontier-reasoning-v4": True,
        },
    )


def test_baseline_and_oracle_pick_expected_models(models_config: Path) -> None:
    registry = load_registry(models_config)
    case = _case()
    assert always_cheapest(registry)(case) == ["tiny-local-extract-v1"]
    assert always_strongest(registry)(case) == ["frontier-reasoning-v4"]
    # oracle = cheapest model that actually succeeds.
    assert oracle(registry)(case) == ["code-specialist-v2"]


def test_simulate_cascade_stops_at_first_success(models_config: Path) -> None:
    registry = load_registry(models_config)
    case = _case()
    # Plan tries general (fails) then code (succeeds): success, escalated, cost = both calls.
    outcome = simulate(["general-local-v3", "code-specialist-v2"], case, registry)
    assert outcome.success is True
    assert outcome.escalated is True
    assert outcome.attempts == 2
    assert outcome.chosen_model == "code-specialist-v2"
    assert outcome.cost_usd > 0


def test_simulate_all_fail(models_config: Path) -> None:
    registry = load_registry(models_config)
    case = _case()
    outcome = simulate(["tiny-local-extract-v1", "general-local-v3"], case, registry)
    assert outcome.success is False
    assert outcome.attempts == 2


def test_simulate_empty_plan_is_zero_cost_failure(models_config: Path) -> None:
    outcome = simulate([], _case(), load_registry(models_config))
    assert outcome == CaseOutcome(
        success=False, cost_usd=0.0, attempts=0, escalated=False, chosen_model=None
    )


def test_metrics_cost_per_success_and_entropy() -> None:
    outcomes = [
        CaseOutcome(success=True, cost_usd=0.10, attempts=1, escalated=False, chosen_model="a"),
        CaseOutcome(success=True, cost_usd=0.30, attempts=2, escalated=True, chosen_model="b"),
        CaseOutcome(success=False, cost_usd=0.20, attempts=1, escalated=False, chosen_model="a"),
    ]
    report = summarize("p", outcomes)
    assert report.success_rate == 2 / 3
    assert report.total_cost_usd == 0.60
    assert report.cost_per_successful_task == 0.60 / 2  # cost over successes
    assert report.escalation_rate == 1 / 3
    assert report.route_entropy > 0  # two distinct models chosen


def test_metrics_no_success_yields_none_cost_per_success() -> None:
    outcomes = [
        CaseOutcome(success=False, cost_usd=0.10, attempts=1, escalated=False, chosen_model="a")
    ]
    assert summarize("p", outcomes).cost_per_successful_task is None
