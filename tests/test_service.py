"""FastAPI service smoke tests. Skipped unless the 'service' extra is installed."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from llm_token_router import Router
from llm_token_router.registry import load_registry
from llm_token_router.service.app import create_app


@pytest.fixture
def client(models_config: Path) -> TestClient:
    router = Router(load_registry(models_config))
    return TestClient(create_app(router))


def test_health(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_list_models(client: TestClient) -> None:
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    assert "frontier-reasoning-v4" in resp.json()["models"]


def test_route_preview_without_invoking_a_model(client: TestClient) -> None:
    payload = {
        "request_id": "req_svc",
        "task": {"family": "f", "operation": "op"},
        "requirements": {"minimum_context_tokens": 70000},
    }
    resp = client.post("/v1/route", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["eligible"] == ["standard-hosted-v4", "frontier-reasoning-v4"]
    assert "tiny-local-extract-v1" in body["excluded"]
