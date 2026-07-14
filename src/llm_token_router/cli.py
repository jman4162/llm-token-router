"""Console entry point for the ``tokenrouter`` command."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from llm_token_router import __version__


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tokenrouter",
        description="Cost-, quality-, latency-, and risk-aware LLM routing.",
    )
    parser.add_argument("--version", action="version", version=f"tokenrouter {__version__}")
    sub = parser.add_subparsers(dest="command")

    validate = sub.add_parser("validate-config", help="Validate a model registry YAML file.")
    validate.add_argument("path", help="Path to a models.yaml registry file.")

    serve = sub.add_parser("serve", help="Run the FastAPI service (requires the 'service' extra).")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--registry", default=None, help="Optional model registry YAML to preload.")

    evaluate = sub.add_parser("evaluate", help="Compare routing policies on an evaluation dataset.")
    evaluate.add_argument("dataset", help="Path to an evaluation dataset JSONL file.")
    evaluate.add_argument("--models", required=True, help="Path to a models.yaml registry file.")
    evaluate.add_argument("--rules", default=None, help="Optional rules YAML.")
    evaluate.add_argument("--priors", default=None, help="Optional priors YAML.")
    evaluate.add_argument(
        "--replay", action="store_true", help="Also run sequential replay to show the router learn."
    )

    return parser


def _cmd_validate_config(path: str) -> int:
    from llm_token_router.registry import load_registry

    registry = load_registry(path)
    enabled = len(registry.enabled_models())
    print(f"OK: {len(registry)} model(s) loaded, {enabled} enabled.")
    return 0


def _cmd_serve(host: str, port: int, registry_path: str | None) -> int:
    try:
        import uvicorn
    except ModuleNotFoundError:
        print(
            "The service requires the 'service' extra: pip install 'llm-token-router[service]'",
        )
        return 1

    from llm_token_router.service.app import create_app

    app = create_app(registry_path=registry_path)
    uvicorn.run(app, host=host, port=port)
    return 0


def _cmd_evaluate(
    dataset_path: str,
    models_path: str,
    rules_path: str | None,
    priors_path: str | None,
    replay: bool,
) -> int:
    from llm_token_router.evaluation import (
        default_policies,
        evaluate,
        evaluate_replay,
        load_dataset,
    )
    from llm_token_router.router import Router

    dataset = load_dataset(dataset_path)
    router = Router.from_configs(models_path, rules_path=rules_path, priors_path=priors_path)
    report = evaluate(dataset, default_policies(router.registry, router), router.registry)
    print(report.to_table())
    print(f"\nPareto frontier: {', '.join(report.pareto())}")

    if replay:
        rr = evaluate_replay(dataset, router, router.registry)

        def _cps(value: float | None) -> str:
            return "n/a" if value is None else f"{value:.6f}"

        print("\nReplay (router learning from realized outcomes):")
        for label, r in (("cold pass", rr.cold), ("warm pass", rr.warm)):
            print(
                f"  {label}  success={r.success_rate * 100:.1f}%  "
                f"total=${r.total_cost_usd:.5f}  $/success={_cps(r.cost_per_successful_task)}"
            )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``tokenrouter`` console script."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "validate-config":
        return _cmd_validate_config(args.path)
    if args.command == "serve":
        return _cmd_serve(args.host, args.port, args.registry)
    if args.command == "evaluate":
        return _cmd_evaluate(args.dataset, args.models, args.rules, args.priors, args.replay)

    parser.print_help()
    return 0
