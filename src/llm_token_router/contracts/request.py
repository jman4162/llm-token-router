"""Canonical request schema (SPEC §9)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from llm_token_router.contracts.enums import DataClass, RiskClass


class Message(BaseModel):
    """A single chat message."""

    role: str
    content: str


class TaskSpec(BaseModel):
    """Task labels for the request. May be caller-supplied or router-inferred."""

    family: str
    operation: str
    risk_class: RiskClass = RiskClass.MEDIUM
    workflow_name: str | None = None
    node_name: str | None = None
    # SPEC §9: if the router infers labels it MUST record that they were inferred.
    inferred: bool = False


class Requirements(BaseModel):
    """Hard requirements the selected route must satisfy (SPEC §9, §12)."""

    minimum_success_probability: float = 0.9
    maximum_cost_usd: float | None = None
    maximum_latency_ms: int | None = None
    required_capabilities: list[str] = Field(default_factory=list)
    required_modalities: list[str] = Field(default_factory=lambda: ["text"])
    minimum_context_tokens: int = 0
    data_classification: DataClass = DataClass.INTERNAL
    allowed_regions: list[str] = Field(default_factory=list)
    allowed_providers: list[str] = Field(default_factory=list)
    denied_providers: list[str] = Field(default_factory=list)


class RoutingOptions(BaseModel):
    """Caller preferences that shape the routing decision (SPEC §9)."""

    strategy: str = "auto"
    allow_cascade: bool = True
    allow_parallel: bool = False
    allow_exploration: bool = False
    objective_profile: str = "balanced"
    policy_version: str = "production"


class BudgetState(BaseModel):
    """Remaining workflow budget carried between agent steps (SPEC §8, §9)."""

    workflow_cost_spent_usd: float = 0.0
    workflow_cost_remaining_usd: float | None = None
    frontier_calls_remaining: int | None = None
    retries_remaining: int | None = None


class CanonicalRequest(BaseModel):
    """Provider-neutral request handed to the router (SPEC §9)."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    messages: list[Message] = Field(default_factory=list)
    task: TaskSpec
    requirements: Requirements = Field(default_factory=Requirements)
    routing: RoutingOptions = Field(default_factory=RoutingOptions)
    budget_state: BudgetState | None = None
    tools: list[dict[str, Any]] = Field(default_factory=list)
    response_schema: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
