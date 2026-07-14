"""Evaluation dataset round-trip and fixture integrity (SPEC §22)."""

from __future__ import annotations

from pathlib import Path

from llm_token_router.contracts.request import CanonicalRequest, TaskSpec
from llm_token_router.evaluation.dataset import EvalCase, EvalDataset, load_dataset, save_dataset
from llm_token_router.registry import load_registry


def _case(case_id: str, family: str = "qa") -> EvalCase:
    return EvalCase(
        case_id=case_id,
        request=CanonicalRequest(request_id=case_id, task=TaskSpec(family=family, operation="op")),
        model_success={"a": True, "b": False},
    )


def test_dataset_jsonl_roundtrip(tmp_path: Path) -> None:
    dataset = EvalDataset([_case("c0"), _case("c1")])
    path = tmp_path / "ds.jsonl"
    save_dataset(dataset, path)
    loaded = load_dataset(path)
    assert len(loaded) == 2
    assert [c.case_id for c in loaded] == ["c0", "c1"]
    assert loaded.cases[0].model_success == {"a": True, "b": False}


def test_committed_fixture_matches_registry(eval_fixture: Path, models_config: Path) -> None:
    dataset = load_dataset(eval_fixture)
    registry_ids = {m.id for m in load_registry(models_config)}
    assert len(dataset) == 40
    for case in dataset:
        assert set(case.model_success).issubset(registry_ids)
        assert case.request.task.family
