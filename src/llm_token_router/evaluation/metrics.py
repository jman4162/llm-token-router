"""Evaluation metrics over a set of case outcomes (SPEC §23).

Cost per successful task is the headline metric (SPEC §11, §23): a policy that is cheap per call but
fails often is not actually cheap. The offline-computable subset is reported here; calibration and
reliability families arrive with later phases.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from llm_token_router.evaluation.simulate import CaseOutcome


@dataclass(frozen=True)
class PolicyReport:
    """Aggregated metrics for one policy over a dataset."""

    name: str
    n: int
    successes: int
    success_rate: float
    total_cost_usd: float
    avg_cost_usd: float
    cost_per_successful_task: float | None  # None when there are zero successes
    escalation_rate: float
    route_entropy: float
    regret_vs_oracle: float | None = None  # cost-per-success minus the oracle's; set by the harness


def _entropy(model_ids: list[str | None]) -> float:
    chosen = [m for m in model_ids if m is not None]
    if not chosen:
        return 0.0
    counts = Counter(chosen)
    total = len(chosen)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def summarize(name: str, outcomes: list[CaseOutcome]) -> PolicyReport:
    """Aggregate per-case outcomes into a :class:`PolicyReport`."""
    n = len(outcomes)
    successes = sum(1 for o in outcomes if o.success)
    total_cost = sum(o.cost_usd for o in outcomes)
    escalations = sum(1 for o in outcomes if o.escalated)
    cost_per_success = total_cost / successes if successes else None
    return PolicyReport(
        name=name,
        n=n,
        successes=successes,
        success_rate=successes / n if n else 0.0,
        total_cost_usd=total_cost,
        avg_cost_usd=total_cost / n if n else 0.0,
        cost_per_successful_task=cost_per_success,
        escalation_rate=escalations / n if n else 0.0,
        route_entropy=_entropy([o.chosen_model for o in outcomes]),
    )
