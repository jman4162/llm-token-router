"""Router.execute(): one-step cascade, outcome recording, and the learning loop (SPEC §15, §16)."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_token_router import Router
from llm_token_router.adapters import FakeAdapter
from llm_token_router.adapters.base import AdapterResponse
from llm_token_router.contracts.request import CanonicalRequest, Message, Requirements, TaskSpec
from llm_token_router.outcomes import InMemoryOutcomeStore
from llm_token_router.policies import HistoricalSuccessPredictor, PriorConfig
from llm_token_router.registry import load_registry
from llm_token_router.validators import RequiredFieldsValidator

_PRIORS = PriorConfig(
    overrides={
        "general-local-v3": (7.0, 3.0),  # 0.70, cheapest above a 0.55 floor
        "code-specialist-v2": (8.0, 2.0),  # 0.80, the escalation target
    },
    min_trials=1000,
)


def _router(models_config: Path, adapter: FakeAdapter, store: InMemoryOutcomeStore) -> Router:
    return Router(
        load_registry(models_config),
        adapter=adapter,
        predictor=HistoricalSuccessPredictor(store, _PRIORS),
        outcome_store=store,
        validators=[RequiredFieldsValidator(["answer"])],
    )


def _request() -> CanonicalRequest:
    return CanonicalRequest(
        request_id="rex",
        messages=[Message(role="user", content="give answer")],
        task=TaskSpec(family="qa", operation="op"),
        requirements=Requirements(minimum_success_probability=0.55),
    )


def _bad_then_good() -> FakeAdapter:
    return FakeAdapter(
        scripted={
            "general-local-v3": AdapterResponse(
                model_id="general-local-v3", content="not json", input_tokens=5, output_tokens=2
            ),
            "code-specialist-v2": AdapterResponse(
                model_id="code-specialist-v2",
                content='{"answer": "ok"}',
                input_tokens=5,
                output_tokens=4,
            ),
        }
    )


def test_execute_escalates_and_accepts_on_fallback(models_config: Path) -> None:
    adapter = _bad_then_good()
    store = InMemoryOutcomeStore()
    result = _router(models_config, adapter, store).execute(_request())

    assert result.escalated is True
    assert result.accepted is True
    assert result.model_id == "code-specialist-v2"
    assert [c[0] for c in adapter.calls] == ["general-local-v3", "code-specialist-v2"]
    assert result.realized_cost_usd > 0


def test_execute_records_one_outcome_per_call(models_config: Path) -> None:
    store = InMemoryOutcomeStore()
    _router(models_config, _bad_then_good(), store).execute(_request())
    # The initial model failed validation; the fallback succeeded.
    assert store.success_stats("general-local-v3", "qa").successes == 0
    assert store.success_stats("general-local-v3", "qa").trials == 1
    assert store.success_stats("code-specialist-v2", "qa").successes == 1


def test_execute_accepts_without_escalation_when_first_output_is_valid(models_config: Path) -> None:
    adapter = FakeAdapter(
        scripted={
            "general-local-v3": AdapterResponse(
                model_id="general-local-v3",
                content='{"answer": "done"}',
                input_tokens=5,
                output_tokens=3,
            )
        }
    )
    store = InMemoryOutcomeStore()
    result = _router(models_config, adapter, store).execute(_request())
    assert result.escalated is False
    assert result.accepted is True
    assert result.model_id == "general-local-v3"
    assert len(adapter.calls) == 1


def test_feedback_loop_moves_the_success_estimate(models_config: Path) -> None:
    store = InMemoryOutcomeStore()
    router = _router(models_config, _bad_then_good(), store)
    # Predictor uses a huge min_trials, so use a fresh predictor with a low threshold to observe.
    observer = HistoricalSuccessPredictor(
        store, PriorConfig(default_alpha=1, default_beta=1, min_trials=1)
    )
    model = router.registry.get("general-local-v3")
    before = observer.estimate(_request(), model).probability
    for _ in range(4):
        router.execute(_request())  # each run records a failure for general-local-v3
    after = observer.estimate(_request(), model).probability
    assert after < before  # repeated failures pull the estimate down


def test_execute_without_adapter_raises(models_config: Path) -> None:
    router = Router(load_registry(models_config))
    with pytest.raises(RuntimeError, match="adapter"):
        router.execute(_request())
