"""Offline evaluation harness (SPEC §22-24).

Compares routing policies against the SPEC §22 baselines and the oracle upper bound on a dataset
with a ground-truth per-model outcome matrix. For v0.2a the matrix is a synthetic fixture: this
exercises the evaluation machinery, not real-model quality.
"""

from __future__ import annotations

from llm_token_router.evaluation.dataset import (
    EvalCase,
    EvalDataset,
    load_dataset,
    save_dataset,
)
from llm_token_router.evaluation.harness import (
    EvalReport,
    ReplayReport,
    default_policies,
    evaluate,
    evaluate_replay,
)
from llm_token_router.evaluation.metrics import PolicyReport, summarize
from llm_token_router.evaluation.simulate import CaseOutcome, simulate

__all__ = [
    "CaseOutcome",
    "EvalCase",
    "EvalDataset",
    "EvalReport",
    "PolicyReport",
    "ReplayReport",
    "default_policies",
    "evaluate",
    "evaluate_replay",
    "load_dataset",
    "save_dataset",
    "simulate",
    "summarize",
]
