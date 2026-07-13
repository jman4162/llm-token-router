"""Constrained route selection (SPEC §7).

Selects the least-expensive feasible route subject to the quality floor and SLA constraints. The
full optimizer depends on the learned predictors (SPEC §14.4) and is deferred; see docs/roadmap.md.
"""

from __future__ import annotations

from llm_token_router.optimizer.select import RoutePrediction, select_cheapest_feasible

__all__ = ["RoutePrediction", "select_cheapest_feasible"]
