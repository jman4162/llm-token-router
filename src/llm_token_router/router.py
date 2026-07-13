"""The :class:`Router` facade wires the routing pipeline together (SPEC §5, §15).

v0.1.0 implements the parts that are pure and offline: capability filtering and mandatory-rule
matching. The learned prediction and constrained-selection steps that turn an eligible set into a
final :class:`RouteDecision` are stubbed — :meth:`Router.route` raises ``NotImplementedError`` until
those land (see docs/roadmap.md). Use :meth:`Router.eligible_routes` and :meth:`Router.rule_target`
in the meantime.
"""

from __future__ import annotations

from llm_token_router.adapters.base import ModelAdapter
from llm_token_router.constraints.filter import FilterResult, capability_filter
from llm_token_router.contracts.decision import RouteDecision
from llm_token_router.contracts.profiles import ObjectiveProfile
from llm_token_router.contracts.request import CanonicalRequest
from llm_token_router.errors import NoEligibleRouteError
from llm_token_router.policies.rules import RuleRouter
from llm_token_router.registry.registry import Registry


class Router:
    """Selects a route for a request against a model registry.

    Args:
        registry: the model registry to route over.
        adapter: optional provider adapter used to execute a chosen route. Not required for
            decision-only use (``/v1/route``).
        rules: optional deterministic rule router evaluated before learned prediction (SPEC §15).
        profiles: optional named objective profiles (SPEC §18).
        policy_id / policy_version: identify the active policy for audit and rollback (SPEC §17).
    """

    def __init__(
        self,
        registry: Registry,
        *,
        adapter: ModelAdapter | None = None,
        rules: RuleRouter | None = None,
        profiles: dict[str, ObjectiveProfile] | None = None,
        policy_id: str = "default",
        policy_version: str = "0.1.0",
    ) -> None:
        self.registry = registry
        self.adapter = adapter
        self.rules = rules
        self.profiles = dict(profiles or {})
        self.policy_id = policy_id
        self.policy_version = policy_version

    def eligible_routes(self, request: CanonicalRequest) -> FilterResult:
        """Return models that satisfy every hard constraint, plus exclusion reasons (SPEC §12)."""
        return capability_filter(request, self.registry.enabled_models())

    def rule_target(self, request: CanonicalRequest) -> str | None:
        """Return the model id chosen by a mandatory rule, if any (SPEC §14.1, §15)."""
        if self.rules is None:
            return None
        return self.rules.match(request)

    def route(self, request: CanonicalRequest) -> RouteDecision:
        """Select a route for ``request`` (SPEC §15).

        Runs the capability filter (raising :class:`NoEligibleRouteError` if nothing survives),
        then raises ``NotImplementedError`` for the learned prediction + constrained selection
        step, which is not yet implemented. Track docs/roadmap.md (v0.1.x).
        """
        result = self.eligible_routes(request)
        if not result.eligible:
            raise NoEligibleRouteError(
                {mid: [r.value for r in reasons] for mid, reasons in result.excluded.items()}
            )
        raise NotImplementedError(
            "End-to-end route selection (prediction + constrained optimization + cascade) is "
            "planned for v0.1.x. Capability filtering is available now via "
            "Router.eligible_routes(); see docs/roadmap.md."
        )
