"""In-memory model registry."""

from __future__ import annotations

from collections.abc import Iterator

from llm_token_router.contracts.registry import ModelEntry


class Registry:
    """A queryable collection of model entries.

    The registry distinguishes the logical set of models from their deployments and preserves
    insertion order so that routing is reproducible.
    """

    def __init__(self, models: list[ModelEntry]) -> None:
        self._models: list[ModelEntry] = list(models)
        ids = [m.id for m in self._models]
        duplicates = {i for i in ids if ids.count(i) > 1}
        if duplicates:
            raise ValueError(f"duplicate model ids in registry: {sorted(duplicates)}")
        self._by_id: dict[str, ModelEntry] = {m.id: m for m in self._models}

    def __len__(self) -> int:
        return len(self._models)

    def __iter__(self) -> Iterator[ModelEntry]:
        return iter(self._models)

    def all(self) -> list[ModelEntry]:
        """Return every registered model in insertion order."""
        return list(self._models)

    def enabled_models(self) -> list[ModelEntry]:
        """Return only models whose policy has ``enabled: true`` (SPEC §10)."""
        return [m for m in self._models if m.policy.enabled]

    def get(self, model_id: str) -> ModelEntry:
        """Return the model with ``model_id`` or raise ``KeyError``."""
        return self._by_id[model_id]
