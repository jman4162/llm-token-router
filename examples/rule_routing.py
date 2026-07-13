"""Rule routing (SPEC §14.1): the deterministic baseline, loaded from policies.example.yaml.

Run: `uv run python examples/rule_routing.py`  (no API keys required)
"""

from __future__ import annotations

from pathlib import Path

import yaml

from llm_token_router import Router
from llm_token_router.contracts.enums import RiskClass
from llm_token_router.contracts.request import CanonicalRequest, TaskSpec
from llm_token_router.policies import Rule, RuleRouter
from llm_token_router.registry import load_registry

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def load_rules() -> RuleRouter:
    data = yaml.safe_load((CONFIGS / "policies.example.yaml").read_text(encoding="utf-8"))
    return RuleRouter(rules=[Rule(when=r["when"], use=r["use"]) for r in data["rules"]])


def main() -> None:
    router = Router(load_registry(CONFIGS / "models.example.yaml"), rules=load_rules())

    scenarios = [
        TaskSpec(family="data", operation="extraction", risk_class=RiskClass.LOW),
        TaskSpec(family="review", operation="architecture_review", risk_class=RiskClass.HIGH),
        TaskSpec(family="ops", operation="triage", risk_class=RiskClass.HIGH),
        TaskSpec(family="chat", operation="qa", risk_class=RiskClass.LOW),
    ]
    for i, task in enumerate(scenarios):
        request = CanonicalRequest(request_id=f"req_demo_rule_{i}", task=task)
        target = router.rule_target(request)
        print(f"{task.operation:20s} risk={task.risk_class.value:6s} -> {target or '(no rule)'}")


if __name__ == "__main__":
    main()
