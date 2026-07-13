"""Beta-posterior success predictor: prior, posterior, and calibration flag (SPEC §14.4, §21)."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_token_router.contracts.registry import Economics, Limits, ModelEntry
from llm_token_router.contracts.request import CanonicalRequest, TaskSpec
from llm_token_router.contracts.training import PolicyOutcome, QualityLabel, TrainingRecord
from llm_token_router.outcomes import InMemoryOutcomeStore
from llm_token_router.policies import HistoricalSuccessPredictor, PriorConfig, load_priors


def _model(model_id: str = "m") -> ModelEntry:
    return ModelEntry(
        id=model_id,
        family="f",
        provider="p",
        limits=Limits(context_tokens=1000, maximum_output_tokens=100),
        economics=Economics(input_usd_per_million_tokens=1.0, output_usd_per_million_tokens=1.0),
    )


def _req(family: str = "qa") -> CanonicalRequest:
    return CanonicalRequest(request_id="r", task=TaskSpec(family=family, operation="op"))


def _outcome(model_id: str, family: str, success: bool) -> TrainingRecord:
    return TrainingRecord(
        model_id=model_id,
        route_id="x",
        request_features={"task_family": family},
        quality=QualityLabel(task_success=success),
        policy=PolicyOutcome(policy_version="0.1.0"),
    )


def test_prior_mean_with_no_data() -> None:
    store = InMemoryOutcomeStore()
    pred = HistoricalSuccessPredictor(
        store, PriorConfig(default_alpha=2, default_beta=2, min_trials=5)
    )
    est = pred.estimate(_req(), _model())
    assert est.probability == pytest.approx(0.5)  # 2 / (2 + 2)
    assert est.trials == 0
    assert est.calibration_established is False


def test_posterior_shifts_with_outcomes() -> None:
    store = InMemoryOutcomeStore()
    for _ in range(4):
        store.record(_outcome("m", "qa", True))
    pred = HistoricalSuccessPredictor(
        store, PriorConfig(default_alpha=2, default_beta=2, min_trials=5)
    )
    est = pred.estimate(_req(), _model())
    assert est.probability == pytest.approx((2 + 4) / (2 + 2 + 4))  # 6/8 = 0.75
    assert est.trials == 4
    assert est.calibration_established is False  # still below min_trials


def test_calibration_flips_at_threshold() -> None:
    store = InMemoryOutcomeStore()
    for i in range(5):
        store.record(_outcome("m", "qa", i < 3))  # 3 successes, 2 failures
    pred = HistoricalSuccessPredictor(
        store, PriorConfig(default_alpha=2, default_beta=2, min_trials=5)
    )
    est = pred.estimate(_req(), _model())
    assert est.trials == 5
    assert est.calibration_established is True
    assert est.probability == pytest.approx((2 + 3) / (2 + 2 + 5))  # 5/9


def test_per_model_override_prior() -> None:
    store = InMemoryOutcomeStore()
    pred = HistoricalSuccessPredictor(store, PriorConfig(overrides={"strong": (9.0, 1.0)}))
    assert pred.estimate(_req(), _model("strong")).probability == pytest.approx(0.9)


def test_load_priors_from_example(configs_dir: Path) -> None:
    priors = load_priors(configs_dir / "priors.example.yaml")
    assert priors.min_trials == 30
    assert priors.for_model("frontier-reasoning-v4") == (9.0, 1.0)
    assert priors.for_model("unknown") == (priors.default_alpha, priors.default_beta)
