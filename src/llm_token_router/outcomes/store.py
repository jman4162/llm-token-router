"""Outcome store: append labeled routing outcomes and aggregate per-model success (SPEC §19).

Outcomes feed the historical success predictor and close the feedback loop from ``/v1/feedback``.
The task family is read from ``TrainingRecord.request_features['task_family']`` so the contract
schema does not need to change.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from llm_token_router.contracts.training import TrainingRecord


@dataclass(frozen=True)
class SuccessStats:
    """Aggregated outcomes for a (model, task family) pair."""

    successes: int = 0
    trials: int = 0


def _family_of(record: TrainingRecord) -> str | None:
    value = record.request_features.get("task_family")
    return value if isinstance(value, str) else None


def _aggregate(records: Iterable[TrainingRecord], model_id: str, task_family: str) -> SuccessStats:
    successes = 0
    trials = 0
    for rec in records:
        if rec.model_id != model_id or _family_of(rec) != task_family:
            continue
        trials += 1
        if rec.quality.task_success:
            successes += 1
    return SuccessStats(successes=successes, trials=trials)


@runtime_checkable
class OutcomeStore(Protocol):
    """Records outcomes and reports per-(model, family) success counts."""

    def record(self, outcome: TrainingRecord) -> None:
        """Persist one labeled outcome."""
        ...

    def success_stats(self, model_id: str, task_family: str) -> SuccessStats:
        """Return successes/trials for a (model, task family) pair."""
        ...

    def __iter__(self) -> Iterator[TrainingRecord]:
        """Iterate over all recorded outcomes."""
        ...


class InMemoryOutcomeStore:
    """Outcome store backed by a list. Used in tests and for ephemeral runs."""

    def __init__(self, records: Iterable[TrainingRecord] | None = None) -> None:
        self._records: list[TrainingRecord] = list(records or [])

    def record(self, outcome: TrainingRecord) -> None:
        self._records.append(outcome)

    def success_stats(self, model_id: str, task_family: str) -> SuccessStats:
        return _aggregate(self._records, model_id, task_family)

    def __iter__(self) -> Iterator[TrainingRecord]:
        return iter(list(self._records))


class JsonlOutcomeStore:
    """Append-only JSONL outcome store (SPEC §19).

    One ``TrainingRecord`` per line. Reads are streamed, so this suits the modest volumes of a
    v0.1 deployment; a Postgres-backed store is planned for v0.2 (docs/roadmap.md).
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def record(self, outcome: TrainingRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(outcome.model_dump_json() + "\n")

    def __iter__(self) -> Iterator[TrainingRecord]:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield TrainingRecord.model_validate_json(line)

    def success_stats(self, model_id: str, task_family: str) -> SuccessStats:
        return _aggregate(self, model_id, task_family)
