"""Simulate a plan against a case's ground-truth outcome matrix (SPEC §22).

Runs the models in a plan in order, stopping at the first success. This mirrors a one-step (or
n-step) cascade but uses the ground-truth success labels instead of a live model call, so evaluation
is deterministic and offline.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_token_router.cost.route_cost import estimate_candidate
from llm_token_router.evaluation.dataset import EvalCase
from llm_token_router.registry.registry import Registry


@dataclass(frozen=True)
class CaseOutcome:
    """The result of running one plan against one case."""

    success: bool
    cost_usd: float
    attempts: int
    escalated: bool
    chosen_model: str | None


def simulate(plan: list[str], case: EvalCase, registry: Registry) -> CaseOutcome:
    """Run ``plan`` against ``case``: attempt models in order, stop at the first success.

    Cost accrues for every model attempted up to and including the first success (or all of them if
    none succeed). An empty plan is a zero-cost failure (nothing eligible was routable).
    """
    if not plan:
        return CaseOutcome(
            success=False, cost_usd=0.0, attempts=0, escalated=False, chosen_model=None
        )

    total_cost = 0.0
    for i, model_id in enumerate(plan):
        total_cost += estimate_candidate(registry.get(model_id), case.request).cost_usd
        if case.model_success.get(model_id, False):
            return CaseOutcome(
                success=True,
                cost_usd=total_cost,
                attempts=i + 1,
                escalated=i > 0,
                chosen_model=model_id,
            )
    return CaseOutcome(
        success=False,
        cost_usd=total_cost,
        attempts=len(plan),
        escalated=len(plan) > 1,
        chosen_model=plan[-1],
    )
