"""The provider adapter interface (SPEC §4.2).

An adapter converts a canonical request into a provider call and normalizes the response. The router
depends only on this Protocol, never on a concrete provider SDK.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from llm_token_router.contracts.request import CanonicalRequest


@dataclass(frozen=True)
class AdapterResponse:
    """A normalized model response with the token usage needed for cost accounting."""

    model_id: str
    content: str
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    finish_reason: str = "stop"
    raw: dict[str, object] = field(default_factory=dict)


@runtime_checkable
class ModelAdapter(Protocol):
    """Executes a request against a specific model and returns a normalized response."""

    def generate(self, model_id: str, request: CanonicalRequest) -> AdapterResponse:
        """Run ``request`` against ``model_id`` and return the normalized response."""
        ...
