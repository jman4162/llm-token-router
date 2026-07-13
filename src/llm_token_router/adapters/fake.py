"""A deterministic, offline model adapter for tests and examples.

``FakeAdapter`` never touches the network. Responses are deterministic functions of the model id and
request, and can be scripted per model, which makes it the workhorse for exercising cascade,
escalation, and validation logic in CI without a paid API.
"""

from __future__ import annotations

from collections.abc import Callable

from llm_token_router.adapters.base import AdapterResponse
from llm_token_router.contracts.request import CanonicalRequest

Responder = Callable[[str, CanonicalRequest], AdapterResponse]


def _default_content(model_id: str, request: CanonicalRequest) -> str:
    last = request.messages[-1].content if request.messages else ""
    return f"[{model_id}] {last}".strip()


class FakeAdapter:
    """A programmable, deterministic adapter.

    Pass ``scripted`` to map a model id to a fixed response, or ``responder`` for a custom function.
    Token counts default to a simple deterministic function of message length so cost estimates are
    stable across runs. The adapter records every call in ``calls`` for assertions.
    """

    def __init__(
        self,
        *,
        scripted: dict[str, AdapterResponse] | None = None,
        responder: Responder | None = None,
    ) -> None:
        self._scripted = dict(scripted or {})
        self._responder = responder
        self.calls: list[tuple[str, str]] = []

    def generate(self, model_id: str, request: CanonicalRequest) -> AdapterResponse:
        prompt = request.messages[-1].content if request.messages else ""
        self.calls.append((model_id, prompt))

        if model_id in self._scripted:
            return self._scripted[model_id]
        if self._responder is not None:
            return self._responder(model_id, request)

        content = _default_content(model_id, request)
        # Deterministic, whitespace-based token proxy — good enough for stable cost tests.
        input_tokens = sum(len(m.content.split()) for m in request.messages)
        output_tokens = max(len(content.split()), 1)
        return AdapterResponse(
            model_id=model_id,
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
