"""FastAPI service smoke tests. Skipped unless the 'service' extra is installed."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from llm_token_router import Router
from llm_token_router.outcomes import InMemoryOutcomeStore
from llm_token_router.service.app import create_app


@pytest.fixture
def router(models_config: Path) -> Router:
    return Router.from_configs(
        str(models_config),
        priors_path=str(models_config.parent / "priors.example.yaml"),
        outcome_store=InMemoryOutcomeStore(),
    )


@pytest.fixture
def client(router: Router) -> TestClient:
    return TestClient(create_app(router))


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_list_models(client: TestClient) -> None:
    assert "frontier-reasoning-v4" in client.get("/v1/models").json()["models"]


def test_route_returns_a_decision(client: TestClient) -> None:
    payload = {
        "request_id": "req_svc",
        "messages": [{"role": "user", "content": "answer please"}],
        "task": {"family": "qa", "operation": "answer"},
        "requirements": {"minimum_success_probability": 0.6},
    }
    resp = client.post("/v1/route", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["selected_route"]["initial_model_id"]
    assert "CAPABILITIES_SATISFIED" in body["reason_codes"]


def test_route_conflict_when_no_eligible_model(client: TestClient) -> None:
    payload = {
        "request_id": "req_svc",
        "task": {"family": "qa", "operation": "answer"},
        "requirements": {"minimum_context_tokens": 10000000},
    }
    assert client.post("/v1/route", json=payload).status_code == 409


def test_route_unprocessable_when_floor_unmet(client: TestClient) -> None:
    payload = {
        "request_id": "req_svc",
        "task": {"family": "qa", "operation": "answer"},
        "requirements": {"minimum_success_probability": 0.999},
    }
    assert client.post("/v1/route", json=payload).status_code == 422


def test_feedback_records_to_the_store(router: Router, client: TestClient) -> None:
    record = {
        "model_id": "general-local-v3",
        "route_id": "direct:general-local-v3",
        "request_features": {"task_family": "qa"},
        "quality": {"task_success": True, "grader_ids": ["human"]},
        "policy": {"policy_version": "0.1.0"},
    }
    resp = client.post("/v1/feedback", json=record)
    assert resp.status_code == 200
    assert resp.json() == {"recorded": True}
    assert router.outcome_store.success_stats("general-local-v3", "qa").successes == 1
