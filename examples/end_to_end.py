"""End-to-end baseline: route, execute with a one-step cascade, and learn from outcomes.

The commodity model returns invalid output and escalates to the specialist; each run records an
outcome, and the commodity model's success estimate falls as failures accumulate.

Run: `uv run python examples/end_to_end.py`  (no API keys required)
"""

from __future__ import annotations

from pathlib import Path

from llm_token_router import Router
from llm_token_router.adapters import FakeAdapter
from llm_token_router.adapters.base import AdapterResponse
from llm_token_router.contracts.request import CanonicalRequest, Message, Requirements, TaskSpec
from llm_token_router.outcomes import InMemoryOutcomeStore
from llm_token_router.validators import RequiredFieldsValidator

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def _request() -> CanonicalRequest:
    return CanonicalRequest(
        request_id="demo",
        messages=[Message(role="user", content="return the answer")],
        task=TaskSpec(family="qa", operation="answer"),
        requirements=Requirements(minimum_success_probability=0.55),
    )


def main() -> None:
    # Commodity output fails required-field validation; the specialist returns valid JSON.
    adapter = FakeAdapter(
        scripted={
            "general-local-v3": AdapterResponse(
                model_id="general-local-v3",
                content="sorry, no JSON here",
                input_tokens=6,
                output_tokens=4,
            ),
            "code-specialist-v2": AdapterResponse(
                model_id="code-specialist-v2",
                content='{"answer": "42"}',
                input_tokens=6,
                output_tokens=5,
            ),
        }
    )
    store = InMemoryOutcomeStore()
    router = Router.from_configs(
        str(CONFIGS / "models.example.yaml"),
        priors_path=str(CONFIGS / "priors.example.yaml"),
        adapter=adapter,
        outcome_store=store,
        validators=[RequiredFieldsValidator(["answer"])],
    )

    general = router.registry.get("general-local-v3")

    first = router.route(_request())
    before = router.predictor.estimate(_request(), general).probability
    calibrated = first.predictions.calibration_established
    print(f"1. planned route:        {first.selected_route.route_id}")
    print(f"   general-local-v3 estimate {before:.2f} (calibrated={calibrated})")

    # Run it: the commodity model fails validation and the cascade escalates to the specialist.
    result = router.execute(_request())
    print(
        f"2. executed:             escalated={result.escalated} accepted={result.accepted} "
        f"final={result.model_id} cost=${result.realized_cost_usd:.6f}"
    )

    # The recorded failure drops general-local-v3 below the 0.55 floor, so the router adapts.
    after = router.predictor.estimate(_request(), general).probability
    second = router.route(_request())
    print(f"3. general-local-v3 estimate {before:.2f} -> {after:.2f} after one failure")
    print(
        f"   re-planned route:     {second.selected_route.route_id}  "
        f"(no longer starts with the commodity model)"
    )


if __name__ == "__main__":
    main()
