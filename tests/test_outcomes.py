"""Outcome store: JSONL round-trip and per-(model, family) aggregation (SPEC §19)."""

from __future__ import annotations

from pathlib import Path

from llm_token_router.contracts.training import (
    PolicyOutcome,
    QualityLabel,
    TrainingRecord,
)
from llm_token_router.outcomes import InMemoryOutcomeStore, JsonlOutcomeStore, SuccessStats


def _outcome(model_id: str, family: str, success: bool) -> TrainingRecord:
    return TrainingRecord(
        model_id=model_id,
        route_id="x",
        request_features={"task_family": family},
        quality=QualityLabel(task_success=success),
        policy=PolicyOutcome(policy_version="0.1.0"),
    )


def test_in_memory_store_aggregates_by_model_and_family() -> None:
    store = InMemoryOutcomeStore()
    store.record(_outcome("m1", "qa", True))
    store.record(_outcome("m1", "qa", False))
    store.record(_outcome("m1", "code", True))
    store.record(_outcome("m2", "qa", True))

    assert store.success_stats("m1", "qa") == SuccessStats(successes=1, trials=2)
    assert store.success_stats("m1", "code") == SuccessStats(successes=1, trials=1)
    assert store.success_stats("m2", "qa") == SuccessStats(successes=1, trials=1)
    assert store.success_stats("m3", "qa") == SuccessStats(successes=0, trials=0)


def test_jsonl_store_roundtrip_and_aggregation(tmp_path: Path) -> None:
    path = tmp_path / "outcomes.jsonl"
    store = JsonlOutcomeStore(path)
    store.record(_outcome("m1", "qa", True))
    store.record(_outcome("m1", "qa", True))
    store.record(_outcome("m1", "qa", False))

    records = list(store)
    assert len(records) == 3
    assert all(r.model_id == "m1" for r in records)
    assert store.success_stats("m1", "qa") == SuccessStats(successes=2, trials=3)


def test_jsonl_store_missing_file_is_empty(tmp_path: Path) -> None:
    store = JsonlOutcomeStore(tmp_path / "nope.jsonl")
    assert list(store) == []
    assert store.success_stats("m", "qa") == SuccessStats(0, 0)
