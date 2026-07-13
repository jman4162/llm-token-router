"""Contracts round-trip against the worked examples in spec/examples/."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_token_router.contracts import (
    CanonicalRequest,
    ModelEntry,
    RouteDecision,
    TrainingRecord,
)


def _roundtrip(model: type, path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    obj = model.model_validate(data)
    assert obj.model_dump(mode="json", exclude_unset=True) == data


def test_request_roundtrip(examples_dir: Path) -> None:
    _roundtrip(CanonicalRequest, examples_dir / "request.json")


def test_decision_roundtrip(examples_dir: Path) -> None:
    _roundtrip(RouteDecision, examples_dir / "decision.json")


def test_training_record_roundtrip(examples_dir: Path) -> None:
    _roundtrip(TrainingRecord, examples_dir / "training_record.json")


def test_registry_entry_forbids_unknown_fields() -> None:
    with pytest.raises(ValueError):
        ModelEntry.model_validate(
            {
                "id": "x",
                "family": "f",
                "provider": "p",
                "limits": {"context_tokens": 1000, "maximum_output_tokens": 100},
                "economics": {
                    "input_usd_per_million_tokens": 1.0,
                    "output_usd_per_million_tokens": 2.0,
                },
                "unexpected_field": True,
            }
        )
