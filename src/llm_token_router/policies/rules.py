"""Deterministic rule router (SPEC §14.1).

Rules map a small set of request attributes to a model id. Rules are the recommended initial
baseline and the mandatory-rule hook in the hybrid policy (SPEC §15): the first matching rule wins.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from llm_token_router.contracts.request import CanonicalRequest

# Request attributes a rule may match against, resolved from the request at match time.
_MATCHERS = {
    "task.family": lambda r: r.task.family,
    "task.operation": lambda r: r.task.operation,
    "risk_class": lambda r: r.task.risk_class.value,
    "objective_profile": lambda r: r.routing.objective_profile,
}


@dataclass(frozen=True)
class Rule:
    """A single ``when -> use`` rule. All ``when`` conditions must match (logical AND)."""

    when: dict[str, str]
    use: str

    def matches(self, request: CanonicalRequest) -> bool:
        for key, expected in self.when.items():
            matcher = _MATCHERS.get(key)
            if matcher is None:
                raise ValueError(f"unknown rule condition key: {key!r}")
            if matcher(request) != expected:
                return False
        return True


@dataclass
class RuleRouter:
    """Evaluates rules in order and returns the model id of the first match, else ``None``."""

    rules: list[Rule] = field(default_factory=list)

    def match(self, request: CanonicalRequest) -> str | None:
        """Return the ``use`` target of the first matching rule, or ``None`` if none match."""
        for rule in self.rules:
            if rule.matches(request):
                return rule.use
        return None
