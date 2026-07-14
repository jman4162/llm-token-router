"""Generate a deterministic synthetic evaluation fixture (benchmarks/eval_fixture.jsonl).

Each case gets a ground-truth success per model drawn from a per-(task-family, model) competence
table, so cheap models pass easy tasks, only strong models pass hard ones, and the code specialist
wins code tasks. The labels are SYNTHETIC — they exercise the harness machinery, not real models.

Run: `uv run python scripts/gen_eval_fixture.py`
"""

from __future__ import annotations

import random
from pathlib import Path

from llm_token_router.contracts.request import (
    CanonicalRequest,
    Message,
    Requirements,
    TaskSpec,
)
from llm_token_router.evaluation.dataset import EvalCase, EvalDataset, save_dataset

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "benchmarks" / "eval_fixture.jsonl"
SEED = 20260713
N_PER_FAMILY = 8

# Per-(family, model) probability that the model succeeds on a task from that family.
COMPETENCE: dict[str, dict[str, float]] = {
    "extract": {
        "tiny-local-extract-v1": 0.90,
        "general-local-v3": 0.95,
        "code-specialist-v2": 0.90,
        "standard-hosted-v4": 0.98,
        "frontier-reasoning-v4": 0.99,
    },
    "summarize": {
        "tiny-local-extract-v1": 0.45,
        "general-local-v3": 0.85,
        "code-specialist-v2": 0.70,
        "standard-hosted-v4": 0.95,
        "frontier-reasoning-v4": 0.98,
    },
    "qa": {
        "tiny-local-extract-v1": 0.35,
        "general-local-v3": 0.70,
        "code-specialist-v2": 0.60,
        "standard-hosted-v4": 0.90,
        "frontier-reasoning-v4": 0.96,
    },
    "code": {
        "tiny-local-extract-v1": 0.10,
        "general-local-v3": 0.50,
        "code-specialist-v2": 0.92,
        "standard-hosted-v4": 0.85,
        "frontier-reasoning-v4": 0.90,
    },
    "reason": {
        "tiny-local-extract-v1": 0.05,
        "general-local-v3": 0.30,
        "code-specialist-v2": 0.40,
        "standard-hosted-v4": 0.75,
        "frontier-reasoning-v4": 0.95,
    },
}

# Per-family operation label, caller quality floor, and rough prompt length (words).
FAMILY_SPEC: dict[str, tuple[str, float, int]] = {
    "extract": ("extraction", 0.55, 40),
    "summarize": ("summarize", 0.55, 120),
    "qa": ("answer", 0.60, 60),
    "code": ("code_generation", 0.60, 200),
    "reason": ("architecture_review", 0.85, 300),
}


def _build() -> EvalDataset:
    rng = random.Random(SEED)
    cases: list[EvalCase] = []
    for family, competence in COMPETENCE.items():
        operation, floor, length = FAMILY_SPEC[family]
        for i in range(N_PER_FAMILY):
            words = max(4, int(rng.gauss(length, length * 0.2)))
            content = " ".join(["token"] * words)
            request = CanonicalRequest(
                request_id=f"{family}-{i:02d}",
                messages=[Message(role="user", content=content)],
                task=TaskSpec(family=family, operation=operation),
                requirements=Requirements(minimum_success_probability=floor),
            )
            model_success = {m: rng.random() < p for m, p in competence.items()}
            cases.append(
                EvalCase(
                    case_id=f"{family}-{i:02d}",
                    request=request,
                    model_success=model_success,
                )
            )
    # Interleave families so difficulty is mixed through the run (matters for replay).
    rng.shuffle(cases)
    return EvalDataset(cases)


def main() -> None:
    dataset = _build()
    save_dataset(dataset, FIXTURE)
    print(f"wrote {len(dataset)} cases to {FIXTURE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
