"""Per-model success predictors (SPEC §14.4, §21).

The learned target is P(task success | request, model) — a per-model prediction, not a single
difficulty score. The v0.1 baseline is a Beta-posterior over recorded outcomes with a declared
prior: with thin history it returns the prior mean and flags that calibration is not established
(SPEC §21). The gradient-boosted learned predictor arrives with the ``ml`` extra (docs/roadmap.md).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import yaml

from llm_token_router.contracts.registry import ModelEntry
from llm_token_router.contracts.request import CanonicalRequest
from llm_token_router.outcomes.store import OutcomeStore


@dataclass(frozen=True)
class SuccessEstimate:
    """A per-model success estimate with an honesty flag (SPEC §21)."""

    probability: float
    calibration_established: bool
    trials: int


@dataclass(frozen=True)
class PriorConfig:
    """Declared Beta(alpha, beta) success priors: a global default plus per-model overrides.

    A prior is policy, not a model fact, so it lives here (and in configs/priors.example.yaml)
    rather than in the model registry.
    """

    default_alpha: float = 2.0
    default_beta: float = 2.0
    min_trials: int = 30
    overrides: dict[str, tuple[float, float]] = field(default_factory=dict)

    def for_model(self, model_id: str) -> tuple[float, float]:
        return self.overrides.get(model_id, (self.default_alpha, self.default_beta))


def load_priors(path: str | Path) -> PriorConfig:
    """Load a :class:`PriorConfig` from YAML (see configs/priors.example.yaml)."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"priors file {path} must parse to a mapping")
    default = data.get("default", {})
    overrides: dict[str, tuple[float, float]] = {}
    for model_id, prior in (data.get("models") or {}).items():
        overrides[model_id] = (float(prior["alpha"]), float(prior["beta"]))
    return PriorConfig(
        default_alpha=float(default.get("alpha", 2.0)),
        default_beta=float(default.get("beta", 2.0)),
        min_trials=int(data.get("min_trials", 30)),
        overrides=overrides,
    )


class SuccessPredictor(Protocol):
    """Estimates the probability that ``model`` will succeed on ``request``."""

    def estimate(self, request: CanonicalRequest, model: ModelEntry) -> SuccessEstimate:
        """Return a per-model success estimate."""
        ...


class HistoricalSuccessPredictor:
    """Beta-posterior success predictor backed by an :class:`OutcomeStore` (SPEC §14.4).

    The posterior mean is ``(alpha + successes) / (alpha + beta + trials)``. Calibration is
    considered established once ``trials >= priors.min_trials``; until then the estimate is the
    declared prior mean and ``calibration_established`` is ``False`` (SPEC §21).
    """

    def __init__(self, store: OutcomeStore, priors: PriorConfig | None = None) -> None:
        self.store = store
        self.priors = priors or PriorConfig()

    def estimate(self, request: CanonicalRequest, model: ModelEntry) -> SuccessEstimate:
        alpha, beta = self.priors.for_model(model.id)
        stats = self.store.success_stats(model.id, request.task.family)
        posterior_mean = (alpha + stats.successes) / (alpha + beta + stats.trials)
        established = stats.trials >= self.priors.min_trials
        return SuccessEstimate(
            probability=posterior_mean,
            calibration_established=established,
            trials=stats.trials,
        )

    def predict(self, request: CanonicalRequest, model: ModelEntry) -> float:
        """Return only the posterior-mean probability (SPEC §14.4)."""
        return self.estimate(request, model).probability
