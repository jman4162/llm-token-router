"""Load and validate a model registry from YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from llm_token_router.contracts.registry import ModelEntry
from llm_token_router.registry.registry import Registry


def parse_registry(data: dict[str, Any]) -> Registry:
    """Build a :class:`Registry` from a parsed mapping with a top-level ``models`` list."""
    raw_models = data.get("models")
    if not isinstance(raw_models, list):
        raise ValueError("registry document must contain a top-level 'models' list")
    models = [ModelEntry.model_validate(entry) for entry in raw_models]
    return Registry(models)


def load_registry(path: str | Path) -> Registry:
    """Load a model registry from a YAML file (SPEC §10)."""
    text = Path(path).read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"registry file {path} must parse to a mapping, got {type(data).__name__}")
    return parse_registry(data)
