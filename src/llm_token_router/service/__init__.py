"""FastAPI service for the router (optional ``service`` extra).

Nothing here is imported by the top-level package, so ``from llm_token_router import Router`` works
without FastAPI installed. Import :func:`create_app` only when the ``service`` extra is present.
"""

from __future__ import annotations

from llm_token_router.service.app import create_app

__all__ = ["create_app"]
