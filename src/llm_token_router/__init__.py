"""llm-token-router: cost-, quality-, latency-, and risk-aware routing for LLM calls.

The public entry point is :class:`Router`. Importing this package pulls only the core
dependencies (pydantic, pyyaml); the FastAPI service, ML predictors, telemetry, and provider
SDKs live behind optional install extras and guarded imports.
"""

from __future__ import annotations

__version__ = "0.1.0"

from llm_token_router.router import Router

__all__ = ["Router", "__version__"]
