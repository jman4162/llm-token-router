"""Harness on the committed fixture: baseline orderings, Pareto, replay, and the CLI (SPEC §22)."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_token_router import Router
from llm_token_router.cli import main
from llm_token_router.evaluation import (
    default_policies,
    evaluate,
    evaluate_replay,
    load_dataset,
)


def _router(models_config: Path, rules_config: Path, priors_config: Path) -> Router:
    return Router.from_configs(
        str(models_config), rules_path=str(rules_config), priors_path=str(priors_config)
    )


def test_router_beats_fixed_tier_baselines(
    eval_fixture: Path, models_config: Path, rules_config: Path, priors_config: Path
) -> None:
    dataset = load_dataset(eval_fixture)
    router = _router(models_config, rules_config, priors_config)
    reports = evaluate(dataset, default_policies(router.registry, router), router.registry).reports

    router_r = reports["router"]
    strongest = reports["always_strongest"]
    cheapest = reports["always_cheapest"]
    oracle_r = reports["oracle"]

    # The router matches or beats every fixed-tier baseline on success rate...
    assert router_r.success_rate >= strongest.success_rate
    assert router_r.success_rate > cheapest.success_rate
    # ...at far lower total cost than brute-force always-strongest...
    assert router_r.total_cost_usd < strongest.total_cost_usd
    # ...bounded below by the oracle, and closer to it than always-strongest is.
    assert oracle_r.cost_per_successful_task is not None
    assert router_r.cost_per_successful_task is not None
    assert router_r.cost_per_successful_task >= oracle_r.cost_per_successful_task
    assert router_r.regret_vs_oracle is not None and router_r.regret_vs_oracle >= 0
    assert router_r.regret_vs_oracle < strongest.regret_vs_oracle  # type: ignore[operator]


def test_oracle_is_on_the_pareto_frontier(
    eval_fixture: Path, models_config: Path, rules_config: Path, priors_config: Path
) -> None:
    dataset = load_dataset(eval_fixture)
    router = _router(models_config, rules_config, priors_config)
    report = evaluate(dataset, default_policies(router.registry, router), router.registry)
    assert "oracle" in report.pareto()


def test_replay_warm_pass_is_no_worse_and_cheaper(
    eval_fixture: Path, models_config: Path, rules_config: Path, priors_config: Path
) -> None:
    dataset = load_dataset(eval_fixture)
    router = _router(models_config, rules_config, priors_config)
    rr = evaluate_replay(dataset, router, router.registry)
    # Learning from correct labels should not reduce success and should not increase cost.
    assert rr.warm.success_rate >= rr.cold.success_rate - 1e-9
    assert rr.warm.total_cost_usd <= rr.cold.total_cost_usd + 1e-12


def test_cli_evaluate_prints_table(
    eval_fixture: Path,
    models_config: Path,
    rules_config: Path,
    priors_config: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = main(
        [
            "evaluate",
            str(eval_fixture),
            "--models",
            str(models_config),
            "--rules",
            str(rules_config),
            "--priors",
            str(priors_config),
            "--replay",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "router" in out and "oracle" in out and "Pareto frontier" in out
    assert "cold pass" in out and "warm pass" in out
