"""Cascade acceptance / escalation policy (SPEC §14.7, §15, §16).

A cascade runs a lower-cost model first, then accepts, repairs, or escalates based on validators and
a calibrated response-quality estimate. The orchestration and the calibrated acceptance model are
deferred; the validator ordering it will call lives in ``llm_token_router.validators``. See
docs/roadmap.md (v0.1.x).
"""

from __future__ import annotations

from enum import Enum

from llm_token_router.adapters.base import AdapterResponse
from llm_token_router.contracts.registry import ModelEntry
from llm_token_router.contracts.request import CanonicalRequest


class Disposition(str, Enum):
    """What to do with a cascade's initial result (SPEC §15)."""

    ACCEPT = "accept"
    RETRY = "retry"
    REPAIR = "repair"
    ESCALATE = "escalate"


def accept_or_escalate(
    result: AdapterResponse,
    route: ModelEntry,
    request: CanonicalRequest,
) -> Disposition:
    """Decide whether to accept a cascade result or escalate it (SPEC §15).

    Not yet implemented — the calibrated acceptance model (SPEC §21) is required first. See
    docs/roadmap.md (v0.1.x).
    """
    raise NotImplementedError(
        "accept_or_escalate is planned for v0.1.x once validators and a calibrated acceptance "
        "model are in place; see docs/roadmap.md."
    )
