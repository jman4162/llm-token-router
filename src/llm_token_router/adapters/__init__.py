"""Provider adapters. Core ships a Protocol and a deterministic fake for offline use.

Concrete provider adapters (LiteLLM, vLLM) live in optional extras and import their SDK lazily, so
importing this package never pulls a provider dependency.
"""

from __future__ import annotations

from llm_token_router.adapters.base import AdapterResponse, ModelAdapter
from llm_token_router.adapters.fake import FakeAdapter

__all__ = ["AdapterResponse", "FakeAdapter", "ModelAdapter"]
