"""Shared fixtures. Network access is blocked so no test can call a real provider."""

from __future__ import annotations

import socket
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS = REPO_ROOT / "configs"
EXAMPLES = REPO_ROOT / "spec" / "examples"


class BlockedNetworkError(RuntimeError):
    """Raised if a test attempts outbound network access."""


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def guard(*args: object, **kwargs: object) -> None:
        raise BlockedNetworkError("network access is disabled in tests")

    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket, "create_connection", guard)


@pytest.fixture
def configs_dir() -> Path:
    return CONFIGS


@pytest.fixture
def examples_dir() -> Path:
    return EXAMPLES


@pytest.fixture
def models_config() -> Path:
    return CONFIGS / "models.example.yaml"


@pytest.fixture
def priors_config() -> Path:
    return CONFIGS / "priors.example.yaml"


@pytest.fixture
def rules_config() -> Path:
    return CONFIGS / "policies.example.yaml"


@pytest.fixture
def eval_fixture() -> Path:
    return REPO_ROOT / "benchmarks" / "eval_fixture.jsonl"
