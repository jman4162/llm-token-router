"""Feature extraction interface (SPEC §13). Learned features are deferred; see docs/roadmap.md."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from llm_token_router.contracts.request import CanonicalRequest


@dataclass(frozen=True)
class RequestFeatures:
    """Pre-execution features describing a request (SPEC §13)."""

    token_count: int = 0
    tool_count: int = 0
    task_family: str = ""
    values: dict[str, Any] = field(default_factory=dict)


class FeatureExtractor(Protocol):
    """Extracts features from a request for use by predictors."""

    def extract(self, request: CanonicalRequest) -> RequestFeatures:
        """Return features for ``request``."""
        ...


class BasicFeatureExtractor:
    """Minimal, dependency-free feature extractor.

    Only the cheap structural features are implemented; embeddings and historical features are
    deferred to the ``ml`` extra (see docs/roadmap.md).
    """

    def extract(self, request: CanonicalRequest) -> RequestFeatures:
        token_count = sum(len(m.content.split()) for m in request.messages)
        return RequestFeatures(
            token_count=token_count,
            tool_count=len(request.tools),
            task_family=request.task.family,
        )
