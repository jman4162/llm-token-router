"""Run policies over a dataset and report cost-per-success, regret, and a Pareto view (SPEC §22-23).

Two modes: :func:`evaluate` scores each policy independently (the router uses its declared priors),
and :func:`evaluate_replay` feeds the router cases in sequence so its estimates learn from realized
outcomes, showing cost-per-success improve across the run.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from llm_token_router.contracts.training import PolicyOutcome, QualityLabel, TrainingRecord
from llm_token_router.errors import RoutingError
from llm_token_router.evaluation.dataset import EvalCase, EvalDataset
from llm_token_router.evaluation.metrics import PolicyReport, summarize
from llm_token_router.evaluation.policies import (
    Policy,
    always_cheapest,
    always_strongest,
    oracle,
    prompt_length_threshold,
    random_policy,
    router_policy,
    task_rules,
)
from llm_token_router.evaluation.simulate import simulate
from llm_token_router.registry.registry import Registry
from llm_token_router.router import Router


@dataclass
class EvalReport:
    """Per-policy reports for one evaluation run."""

    reports: dict[str, PolicyReport]

    def to_table(self) -> str:
        header = (
            f"{'policy':22s} {'success%':>9s} {'$/success':>12s} "
            f"{'total$':>10s} {'escal%':>8s} {'regret':>10s}"
        )
        lines = [header, "-" * len(header)]
        for r in self.reports.values():
            cps = (
                "n/a" if r.cost_per_successful_task is None else f"{r.cost_per_successful_task:.6f}"
            )
            regret = "-" if r.regret_vs_oracle is None else f"{r.regret_vs_oracle:.6f}"
            lines.append(
                f"{r.name:22s} {r.success_rate * 100:8.1f}% {cps:>12s} "
                f"{r.total_cost_usd:10.5f} {r.escalation_rate * 100:7.1f}% {regret:>10s}"
            )
        return "\n".join(lines)

    def pareto(self) -> list[str]:
        """Policy names on the cost-per-success / success-rate Pareto frontier (lower cost, higher
        success dominate). Policies with no successes are excluded."""
        scored = {
            name: r for name, r in self.reports.items() if r.cost_per_successful_task is not None
        }
        frontier: list[str] = []
        for name, r in scored.items():
            dominated = any(
                other.cost_per_successful_task <= r.cost_per_successful_task  # type: ignore[operator]
                and other.success_rate >= r.success_rate
                and (other.cost_per_successful_task, -other.success_rate)
                != (r.cost_per_successful_task, -r.success_rate)
                for oname, other in scored.items()
                if oname != name
            )
            if not dominated:
                frontier.append(name)
        return frontier


def evaluate(dataset: EvalDataset, policies: dict[str, Policy], registry: Registry) -> EvalReport:
    """Score each policy over the dataset. If an ``oracle`` policy is present, fill in regret."""
    reports: dict[str, PolicyReport] = {}
    for name, policy in policies.items():
        outcomes = [simulate(policy(case), case, registry) for case in dataset]
        reports[name] = summarize(name, outcomes)

    oracle_report = reports.get("oracle")
    if oracle_report is not None and oracle_report.cost_per_successful_task is not None:
        base = oracle_report.cost_per_successful_task
        for name, r in reports.items():
            if r.cost_per_successful_task is not None:
                reports[name] = replace(r, regret_vs_oracle=r.cost_per_successful_task - base)
    return EvalReport(reports=reports)


def default_policies(registry: Registry, router: Router, *, seed: int = 0) -> dict[str, Policy]:
    """The SPEC §22 comparator set plus the router and the oracle upper bound."""
    policies: dict[str, Policy] = {
        "always_cheapest": always_cheapest(registry),
        "always_strongest": always_strongest(registry),
        "random": random_policy(registry, seed=seed),
        "prompt_length": prompt_length_threshold(registry),
        "router": router_policy(router),
        "oracle": oracle(registry),
    }
    if router.rules is not None:
        policies["task_rules"] = task_rules(registry, router.rules)
    return policies


@dataclass
class ReplayReport:
    """Router performance on a cold pass (priors only) vs a warm pass (after learning)."""

    cold: PolicyReport
    warm: PolicyReport


def _router_plan(router: Router, case: EvalCase) -> list[str]:
    try:
        decision = router.route(case.request)
    except RoutingError:
        return []
    return [decision.selected_route.initial_model_id, *decision.selected_route.fallback_route_ids]


def _replay_pass(
    dataset: EvalDataset, router: Router, registry: Registry, name: str
) -> PolicyReport:
    """One pass over the dataset, recording each attempted model's ground-truth label (SPEC §19)."""
    outcomes = []
    for case in dataset:
        plan = _router_plan(router, case)
        outcome = simulate(plan, case, registry)
        outcomes.append(outcome)
        for model_id in plan[: outcome.attempts]:
            router.outcome_store.record(
                TrainingRecord(
                    model_id=model_id,
                    route_id="replay",
                    request_features={"task_family": case.request.task.family},
                    quality=QualityLabel(
                        task_success=case.model_success.get(model_id, False),
                        grader_ids=["ground_truth"],
                    ),
                    policy=PolicyOutcome(policy_version=router.policy_version),
                )
            )
    return summarize(name, outcomes)


def evaluate_replay(dataset: EvalDataset, router: Router, registry: Registry) -> ReplayReport:
    """Two passes over the dataset. The warm pass sees the cold pass's recorded outcomes, so its
    per-(model, family) estimates have adapted (SPEC §19). Compares the two to show learning."""
    cold = _replay_pass(dataset, router, registry, "router_cold")
    warm = _replay_pass(dataset, router, registry, "router_warm")
    return ReplayReport(cold=cold, warm=warm)
