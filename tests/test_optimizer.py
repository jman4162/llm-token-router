"""Constrained selection: cheapest feasible route above the quality floor (SPEC §7)."""

from __future__ import annotations

from llm_token_router.optimizer import RoutePrediction, select_cheapest_feasible


def _preds() -> list[RoutePrediction]:
    return [
        RoutePrediction(
            "general-local-v3", p_success=0.76, expected_cost_usd=0.01, expected_latency_ms=2000
        ),
        RoutePrediction(
            "code-specialist-v2", p_success=0.94, expected_cost_usd=0.05, expected_latency_ms=6000
        ),
        RoutePrediction(
            "standard-hosted-v4", p_success=0.96, expected_cost_usd=0.11, expected_latency_ms=8000
        ),
        RoutePrediction(
            "frontier-reasoning-v4",
            p_success=0.99,
            expected_cost_usd=0.42,
            expected_latency_ms=18000,
        ),
    ]


def test_picks_cheapest_above_quality_floor() -> None:
    # Floor 0.93 rejects the 0.76 model; cheapest survivor is the code specialist.
    chosen = select_cheapest_feasible(_preds(), minimum_success_probability=0.93)
    assert chosen is not None
    assert chosen.model_id == "code-specialist-v2"


def test_latency_ceiling_forces_a_faster_route() -> None:
    chosen = select_cheapest_feasible(
        _preds(), minimum_success_probability=0.93, maximum_latency_ms=7000
    )
    assert chosen is not None
    assert chosen.model_id == "code-specialist-v2"


def test_returns_none_when_no_route_is_feasible() -> None:
    assert select_cheapest_feasible(_preds(), minimum_success_probability=0.999) is None


def test_cost_ceiling_is_enforced() -> None:
    chosen = select_cheapest_feasible(
        _preds(), minimum_success_probability=0.97, maximum_cost_usd=0.30
    )
    # Only the frontier model clears 0.97, but it exceeds the $0.30 ceiling.
    assert chosen is None


def test_tie_break_prefers_higher_success_then_id() -> None:
    preds = [
        RoutePrediction("b", p_success=0.95, expected_cost_usd=0.10, expected_latency_ms=100),
        RoutePrediction("a", p_success=0.97, expected_cost_usd=0.10, expected_latency_ms=100),
    ]
    chosen = select_cheapest_feasible(preds, minimum_success_probability=0.9)
    assert chosen is not None
    assert chosen.model_id == "a"
