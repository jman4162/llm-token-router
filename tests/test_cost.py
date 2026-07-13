"""Cost estimation, checked against the worked examples in SPEC §11."""

from __future__ import annotations

import pytest

from llm_token_router.contracts.registry import Economics, Limits, ModelEntry
from llm_token_router.cost import TokenUsage, estimate_call_cost, expected_route_cost


def test_expected_route_cost_matches_spec_example() -> None:
    # SPEC §11: 0.01 + 0.35 * 0.40 = 0.15
    assert expected_route_cost(0.01, p_escalate=0.35, c_escalation=0.40) == pytest.approx(0.15)
    # SPEC §11: 0.11 + 0.03 * 0.40 = 0.122
    assert expected_route_cost(0.11, p_escalate=0.03, c_escalation=0.40) == pytest.approx(0.122)


def test_expected_route_cost_is_monotonic_in_escalation_probability() -> None:
    low = expected_route_cost(0.01, p_escalate=0.1, c_escalation=0.40)
    high = expected_route_cost(0.01, p_escalate=0.5, c_escalation=0.40)
    assert high > low


def test_expected_route_cost_rejects_out_of_range_probability() -> None:
    with pytest.raises(ValueError):
        expected_route_cost(0.01, p_escalate=1.5, c_escalation=0.40)


def _model(**econ: float) -> ModelEntry:
    return ModelEntry(
        id="m",
        family="f",
        provider="p",
        limits=Limits(context_tokens=1000, maximum_output_tokens=1000),
        economics=Economics(**econ),  # type: ignore[arg-type]
    )


def test_estimate_call_cost_prices_input_and_output() -> None:
    model = _model(input_usd_per_million_tokens=1.0, output_usd_per_million_tokens=2.0)
    cost = estimate_call_cost(model, TokenUsage(input_tokens=1_000_000, output_tokens=500_000))
    assert cost == pytest.approx(1.0 + 1.0)


def test_estimate_call_cost_uses_cached_rate_for_cached_input() -> None:
    model = _model(
        input_usd_per_million_tokens=10.0,
        output_usd_per_million_tokens=0.0,
        cached_input_usd_per_million_tokens=1.0,
    )
    # 1M input tokens, 800k cached: 200k * 10 + 800k * 1 = 2.0 + 0.8
    cost = estimate_call_cost(
        model, TokenUsage(input_tokens=1_000_000, cached_input_tokens=800_000)
    )
    assert cost == pytest.approx(2.0 + 0.8)


def test_estimate_call_cost_adds_fixed_fee() -> None:
    model = _model(
        input_usd_per_million_tokens=0.0,
        output_usd_per_million_tokens=0.0,
        fixed_request_cost_usd=0.005,
    )
    assert estimate_call_cost(model, TokenUsage()) == pytest.approx(0.005)
