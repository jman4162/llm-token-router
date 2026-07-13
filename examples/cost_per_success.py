"""Cost per successful task (SPEC §11): why a cheap model that escalates can cost more.

Run: `uv run python examples/cost_per_success.py`  (no API keys required)
"""

from __future__ import annotations

from llm_token_router.cost import expected_route_cost


def main() -> None:
    # A commodity model is cheap per call but escalates 35% of the time to a $0.40 frontier model.
    commodity = expected_route_cost(0.01, p_escalate=0.35, c_escalation=0.40)
    # A standard model costs more up front but rarely escalates.
    standard = expected_route_cost(0.11, p_escalate=0.03, c_escalation=0.40)

    print(f"commodity-first expected cost: ${commodity:.3f}")
    print(f"standard-first  expected cost: ${standard:.3f}")
    cheaper = "standard" if standard < commodity else "commodity"
    print(f"cheaper per successful task:   {cheaper}")


if __name__ == "__main__":
    main()
