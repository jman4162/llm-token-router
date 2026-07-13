"""Cascade acceptance / escalation (SPEC §14.7, §15, §16).

A cascade runs a lower-cost model first, then accepts or escalates based on validators run
cheapest-first. v0.1 acceptance is validator-driven: any hard failure escalates, otherwise accept.
The calibrated response-quality acceptance model (SPEC §21) is deferred; see docs/roadmap.md.
"""

from __future__ import annotations

from enum import Enum

from llm_token_router.adapters.base import AdapterResponse
from llm_token_router.validators.basic import ValidationResult, Validator


class Disposition(str, Enum):
    """What to do with a cascade's result (SPEC §15)."""

    ACCEPT = "accept"
    ESCALATE = "escalate"


def accept_or_escalate(
    result: AdapterResponse,
    validators: list[Validator],
) -> tuple[Disposition, list[ValidationResult]]:
    """Run validators cheapest-first; escalate on the first hard failure, else accept (SPEC §16).

    Returns the disposition and every validation result run, so the caller can record them.
    """
    outcomes: list[ValidationResult] = []
    for validator in validators:
        outcome = validator.validate(result.content)
        outcomes.append(outcome)
        if outcome.hard_failure:
            return Disposition.ESCALATE, outcomes
    return Disposition.ACCEPT, outcomes
