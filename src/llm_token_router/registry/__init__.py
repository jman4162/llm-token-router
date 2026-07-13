"""Model registry: load and query versioned model entries (SPEC §10)."""

from __future__ import annotations

from llm_token_router.registry.loader import load_registry, parse_registry
from llm_token_router.registry.registry import Registry

__all__ = ["Registry", "load_registry", "parse_registry"]
