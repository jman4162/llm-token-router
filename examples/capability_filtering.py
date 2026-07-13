"""Capability filtering (SPEC §12): which models are eligible, and why the others are not.

Run: `uv run python examples/capability_filtering.py`  (no API keys required)
"""

from __future__ import annotations

from pathlib import Path

from llm_token_router import Router
from llm_token_router.contracts.request import (
    CanonicalRequest,
    Message,
    Requirements,
    TaskSpec,
)
from llm_token_router.registry import load_registry

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def main() -> None:
    registry = load_registry(CONFIGS / "models.example.yaml")
    router = Router(registry)

    # A long-context code review that needs tools and structured output. This eliminates the small
    # local models on context length regardless of how cheap they are.
    request = CanonicalRequest(
        request_id="req_demo_filter",
        messages=[Message(role="user", content="Review this 70k-token pull request.")],
        task=TaskSpec(family="software_engineering", operation="code_review"),
        requirements=Requirements(
            required_capabilities=["tool_calling", "structured_output"],
            minimum_context_tokens=70000,
        ),
    )

    result = router.eligible_routes(request)
    print("Eligible:")
    for model_id in result.eligible_ids:
        print(f"  + {model_id}")
    print("Excluded:")
    for model_id, reasons in result.excluded.items():
        print(f"  - {model_id}: {', '.join(r.value for r in reasons)}")


if __name__ == "__main__":
    main()
