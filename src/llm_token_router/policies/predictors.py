"""Per-model success predictors (SPEC §14.4).

The learned target is P(task success | request, workflow state, model, configuration) — a per-model
prediction rather than a single difficulty score. Only the interface is defined here; the
historical-rate and gradient-boosted implementations arrive with the ``ml`` extra (docs/roadmap.md).
"""

from __future__ import annotations

from typing import Protocol

from llm_token_router.contracts.registry import ModelEntry
from llm_token_router.contracts.request import CanonicalRequest


class SuccessPredictor(Protocol):
    """Predicts the probability that ``model`` will succeed on ``request``."""

    def predict(self, request: CanonicalRequest, model: ModelEntry) -> float:
        """Return a probability in [0, 1]. SHOULD be calibrated before use (SPEC §21)."""
        ...


class HistoricalSuccessPredictor:
    """Placeholder for the per-model historical success-rate predictor (SPEC §14.4, §32).

    Not yet implemented; see docs/roadmap.md (v0.2).
    """

    def predict(self, request: CanonicalRequest, model: ModelEntry) -> float:
        raise NotImplementedError(
            "HistoricalSuccessPredictor is planned for v0.2; install the 'ml' extra and track "
            "docs/roadmap.md."
        )
