"""Similarity (k-nearest-neighbor) router (SPEC §14.2).

Finds comparable historical requests and reuses their observed model outcomes. A valid baseline, but
it needs an embedding model and an outcome store, so it is deferred to the ``ml`` extra. See
docs/roadmap.md (v0.2).
"""

from __future__ import annotations

from llm_token_router.contracts.registry import ModelEntry
from llm_token_router.contracts.request import CanonicalRequest


class KnnRouter:
    """Placeholder for the kNN similarity router."""

    def route(self, request: CanonicalRequest, candidates: list[ModelEntry]) -> ModelEntry:
        raise NotImplementedError(
            "KnnRouter is planned for v0.2 (needs embeddings + an outcome store); see "
            "docs/roadmap.md."
        )
