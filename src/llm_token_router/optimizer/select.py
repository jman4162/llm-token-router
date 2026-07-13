"""Constrained selection: cheapest route above the quality floor (SPEC §7).

This is the deterministic optimization step. It is pure and testable on its own; the predictions it
consumes come from predictors that are still stubbed (SPEC §14.4, docs/roadmap.md).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RoutePrediction:
    """Predicted metrics for one candidate route (SPEC §7)."""

    model_id: str
    p_success: float
    expected_cost_usd: float
    expected_latency_ms: int


def select_cheapest_feasible(
    predictions: list[RoutePrediction],
    *,
    minimum_success_probability: float,
    maximum_latency_ms: int | None = None,
    maximum_cost_usd: float | None = None,
) -> RoutePrediction | None:
    """Return the least-expensive prediction that satisfies all constraints, or ``None``.

    Implements ``argmin cost`` subject to ``p_success >= p_min`` and the optional latency and cost
    ceilings (SPEC §7). Ties on cost are broken by higher predicted success, then by model id, so
    the result is deterministic.
    """
    feasible = [
        p
        for p in predictions
        if p.p_success >= minimum_success_probability
        and (maximum_latency_ms is None or p.expected_latency_ms <= maximum_latency_ms)
        and (maximum_cost_usd is None or p.expected_cost_usd <= maximum_cost_usd)
    ]
    if not feasible:
        return None
    return min(feasible, key=lambda p: (p.expected_cost_usd, -p.p_success, p.model_id))
