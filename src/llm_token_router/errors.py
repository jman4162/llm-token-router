"""Typed errors raised by the router."""

from __future__ import annotations


class RoutingError(Exception):
    """Base class for routing failures."""


class NoEligibleRouteError(RoutingError):
    """No model satisfied the hard capability and governance constraints (SPEC §12)."""

    def __init__(self, excluded: dict[str, list[str]]) -> None:
        self.excluded = excluded
        super().__init__(f"no eligible route; all models excluded: {excluded}")


class QualityFloorUnmetError(RoutingError):
    """Eligible models exist but none cleared the quality floor / SLAs (SPEC §7, §15).

    Carries the best available candidate so the caller can decide whether to relax the floor,
    rather than silently downgrading to a route below the required quality.
    """

    def __init__(self, floor: float, best_model_id: str | None, best_probability: float) -> None:
        self.floor = floor
        self.best_model_id = best_model_id
        self.best_probability = best_probability
        super().__init__(
            f"no route met the quality floor {floor}; best was {best_model_id} "
            f"at {best_probability:.3f}"
        )
