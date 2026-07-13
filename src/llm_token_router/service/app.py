"""FastAPI application factory (SPEC §29). Requires the ``service`` extra.

Uses an app factory (``create_app``) rather than a module-level ``app`` so tests and
``uvicorn --factory`` can inject a configured :class:`Router`.
"""

from __future__ import annotations

from llm_token_router.contracts.request import CanonicalRequest
from llm_token_router.registry import Registry, load_registry
from llm_token_router.router import Router

try:
    from fastapi import FastAPI
    from pydantic import BaseModel
except ModuleNotFoundError as exc:  # pragma: no cover - exercised only without the extra
    raise ModuleNotFoundError(
        "The FastAPI service requires the 'service' extra: pip install 'llm-token-router[service]'"
    ) from exc


class RoutePreview(BaseModel):
    """Partial route response for v0.1: eligible set, exclusions, and any rule target.

    Full :class:`~llm_token_router.contracts.decision.RouteDecision` output arrives with the
    prediction + selection step (docs/roadmap.md).
    """

    eligible: list[str]
    excluded: dict[str, list[str]]
    rule_target: str | None
    note: str


def create_app(
    router: Router | None = None,
    *,
    registry_path: str | None = None,
) -> FastAPI:
    """Build the FastAPI app around a :class:`Router`.

    Provide ``router`` directly (e.g. in tests) or ``registry_path`` to load one from YAML. With
    neither, the app starts with an empty registry.
    """
    if router is None:
        registry = load_registry(registry_path) if registry_path else Registry([])
        router = Router(registry)

    active_router = router
    app = FastAPI(title="llm-token-router", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    def list_models() -> dict[str, list[str]]:
        return {"models": [m.id for m in active_router.registry.all()]}

    @app.post("/v1/route", response_model=RoutePreview)
    def route(request: CanonicalRequest) -> RoutePreview:
        result = active_router.eligible_routes(request)
        return RoutePreview(
            eligible=result.eligible_ids,
            excluded={mid: [r.value for r in reasons] for mid, reasons in result.excluded.items()},
            rule_target=active_router.rule_target(request),
            note="v0.1: capability filtering only; full decision selection is on the roadmap.",
        )

    return app
