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


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``tokenrouter`` console script."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "validate-config":
        return _cmd_validate_config(args.path)
    if args.command == "serve":
        return _cmd_serve(args.host, args.port, args.registry)

    parser.print_help()
    return 0
