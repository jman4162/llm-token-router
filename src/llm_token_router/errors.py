"""Typed errors raised by the router."""

from __future__ import annotations


class RoutingError(Exception):
    """Base class for routing failures."""


class NoEligibleRouteError(RoutingError):
    """No model satisfied the hard capability and governance constraints (SPEC §12)."""

    def __init__(self, excluded: dict[str, list[str]]) -> None:
        self.excluded = excluded
        super().__init__(f"no eligible route; all models excluded: {excluded}")
