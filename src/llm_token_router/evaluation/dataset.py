"""Evaluation dataset with a ground-truth per-model outcome matrix (SPEC §22, §24).

Each case pairs a request with the success (and optional quality) of *every* candidate model. That
complete outcome matrix is what offline evaluation needs to compute the oracle and every baseline.
For v0.2a these labels come from a synthetic fixture; real labels need graders (future work).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from pydantic import BaseModel, Field

from llm_token_router.contracts.request import CanonicalRequest


class EvalCase(BaseModel):
    """One evaluation case: a request plus ground-truth success per model."""

    case_id: str
    request: CanonicalRequest
    model_success: dict[str, bool]
    model_quality: dict[str, float] = Field(default_factory=dict)


class EvalDataset:
    """An ordered collection of :class:`EvalCase`."""

    def __init__(self, cases: list[EvalCase]) -> None:
        self.cases = list(cases)

    def __len__(self) -> int:
        return len(self.cases)

    def __iter__(self) -> Iterator[EvalCase]:
        return iter(self.cases)


def load_dataset(path: str | Path) -> EvalDataset:
    """Load an :class:`EvalDataset` from a JSONL file (one :class:`EvalCase` per line)."""
    cases: list[EvalCase] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                cases.append(EvalCase.model_validate_json(line))
    return EvalDataset(cases)


def save_dataset(dataset: EvalDataset, path: str | Path) -> None:
    """Write an :class:`EvalDataset` to a JSONL file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for case in dataset:
            fh.write(case.model_dump_json() + "\n")
