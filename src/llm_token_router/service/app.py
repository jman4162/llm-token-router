"""FastAPI application factory (SPEC §29). Requires the ``service`` extra.

Uses an app factory (``create_app``) rather than a module-level ``app`` so tests and
``uvicorn --factory`` can inject a configured :class:`Router`.
"""

from __future__ import annotations

from llm_token_router.contracts.decision import RouteDecision
from llm_token_router.contracts.request import CanonicalRequest
from llm_token_router.contracts.training import TrainingRecord
from llm_token_router.errors import NoEligibleRouteError, QualityFloorUnmetError
from llm_token_router.outcomes import OutcomeStore
from llm_token_router.registry import Registry, load_registry
from llm_token_router.router import Router

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
except ModuleNotFoundError as exc:  # pragma: no cover - exercised only without the extra
    raise ModuleNotFoundError(
        "The FastAPI service requires the 'service' extra: pip install 'llm-token-router[service]'"
    ) from exc


class FeedbackAck(BaseModel):
    """Acknowledgement that an outcome was recorded."""

    recorded: bool = True


def create_app(
    router: Router | None = None,
    *,
    registry_path: str | None = None,
    outcome_store: OutcomeStore | None = None,
) -> FastAPI:
    """Build the FastAPI app around a :class:`Router`.

    Provide ``router`` directly (e.g. in tests) or ``registry_path`` to load one from YAML. With
    neither, the app starts with an empty registry. ``/v1/feedback`` records to the router's
    outcome store, so feedback influences later ``/v1/route`` success estimates.
    """
    if router is None:
        registry = load_registry(registry_path) if registry_path else Registry([])
        router = Router(registry, outcome_store=outcome_store)

    active_router = router
    app = FastAPI(title="llm-token-router", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    def list_models() -> dict[str, list[str]]:
        return {"models": [m.id for m in active_router.registry.all()]}

    @app.post("/v1/route", response_model=RouteDecision)
    def route(request: CanonicalRequest) -> RouteDecision:
        try:
            return active_router.route(request)
        except NoEligibleRouteError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except QualityFloorUnmetError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/v1/feedback", response_model=FeedbackAck)
    def feedback(record: TrainingRecord) -> FeedbackAck:
        active_router.outcome_store.record(record)
        return FeedbackAck()

    return app
