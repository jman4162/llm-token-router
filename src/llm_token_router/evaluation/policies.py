"""Comparator policies for offline evaluation (SPEC §22).

Each policy maps an :class:`EvalCase` to a *plan*: an ordered list of model ids (initial first, then
any cascade fallbacks). The simulator later runs the plan against the case's ground-truth matrix.
Every policy respects hard constraints by filtering with :func:`capability_filter` first.
"""

from __future__ import annotations

import random
from collections.abc import Callable

from llm_token_router.constraints import capability_filter
from llm_token_router.contracts.registry import ModelEntry
from llm_token_router.cost.route_cost import estimate_candidate
from llm_token_router.errors import RoutingError
from llm_token_router.evaluation.dataset import EvalCase
from llm_token_router.features.extractor import BasicFeatureExtractor
from llm_token_router.policies.rules import RuleRouter
from llm_token_router.registry.registry import Registry
from llm_token_router.router import Router

# A policy turns a case into an ordered plan of model ids.
Policy = Callable[[EvalCase], list[str]]


def _eligible(case: EvalCase, registry: Registry) -> list[ModelEntry]:
    return capability_filter(case.request, registry.enabled_models()).eligible


def _by_cost(models: list[ModelEntry], case: EvalCase) -> list[ModelEntry]:
    return sorted(models, key=lambda m: estimate_candidate(m, case.request).cost_usd)


def always_cheapest(registry: Registry) -> Policy:
    """Always route to the cheapest eligible model."""

    def policy(case: EvalCase) -> list[str]:
        eligible = _by_cost(_eligible(case, registry), case)
        return [eligible[0].id] if eligible else []

    return policy


def always_strongest(registry: Registry) -> Policy:
    """Always route to the most expensive eligible model (a proxy for the strongest tier)."""

    def policy(case: EvalCase) -> list[str]:
        eligible = _by_cost(_eligible(case, registry), case)
        return [eligible[-1].id] if eligible else []

    return policy


def random_policy(registry: Registry, seed: int = 0) -> Policy:
    """Route to a random eligible model (deterministic given the seed)."""
    rng = random.Random(seed)

    def policy(case: EvalCase) -> list[str]:
        eligible = _eligible(case, registry)
        return [rng.choice(eligible).id] if eligible else []

    return policy


def prompt_length_threshold(registry: Registry, threshold_tokens: int = 100) -> Policy:
    """Cheapest eligible model for short prompts, strongest for long ones."""
    extractor = BasicFeatureExtractor()

    def policy(case: EvalCase) -> list[str]:
        eligible = _by_cost(_eligible(case, registry), case)
        if not eligible:
            return []
        tokens = extractor.extract(case.request).token_count
        return [eligible[0].id] if tokens <= threshold_tokens else [eligible[-1].id]

    return policy


def task_rules(registry: Registry, rules: RuleRouter) -> Policy:
    """Use a rule's target when it fires and is eligible, else the cheapest eligible model."""

    def policy(case: EvalCase) -> list[str]:
        eligible = _by_cost(_eligible(case, registry), case)
        if not eligible:
            return []
        target = rules.match(case.request)
        eligible_ids = {m.id for m in eligible}
        if target is not None and target in eligible_ids:
            return [target]
        return [eligible[0].id]

    return policy


def router_policy(router: Router) -> Policy:
    """Use the full router, expanding its cascade plan (initial + fallbacks)."""

    def policy(case: EvalCase) -> list[str]:
        try:
            decision = router.route(case.request)
        except RoutingError:
            return []
        route = decision.selected_route
        return [route.initial_model_id, *route.fallback_route_ids]

    return policy


def oracle(registry: Registry) -> Policy:
    """The analytical upper bound: cheapest eligible model that actually succeeds (SPEC §22)."""

    def policy(case: EvalCase) -> list[str]:
        eligible = _by_cost(_eligible(case, registry), case)
        for model in eligible:
            if case.model_success.get(model.id, False):
                return [model.id]
        # No eligible model succeeds; fall back to cheapest so cost is still counted.
        return [eligible[0].id] if eligible else []

    return policy
