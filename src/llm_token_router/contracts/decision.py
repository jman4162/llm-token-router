"""Route decision schema (SPEC §17)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from llm_token_router.contracts.enums import ReasonCode


class SelectedRoute(BaseModel):
    """The route the router chose, including any fallback sequence."""

    route_id: str
    initial_model_id: str
    deployment_id: str | None = None
    fallback_route_ids: list[str] = Field(default_factory=list)
    acceptance_policy_id: str | None = None


class Predictions(BaseModel):
    """Predicted outcome metrics for the selected route."""

    success_probability: float
    expected_cost_usd: float
    expected_latency_ms: int
    escalation_probability: float = 0.0
    # False when the success probability is a declared prior, not yet calibrated (SPEC §21).
    calibration_established: bool = True


class ConstraintCheck(BaseModel):
    """Which hard constraints the selected route satisfied."""

    quality_floor_satisfied: bool
    latency_sla_satisfied: bool
    governance_satisfied: bool


class PolicyRef(BaseModel):
    """Identifies the policy that produced the decision, for audit and rollback."""

    policy_id: str
    policy_version: str
    router_model_version: str | None = None


class ExplorationInfo(BaseModel):
    """Records whether the decision was exploratory and its selection propensity."""

    is_exploration: bool = False
    selection_probability: float = 1.0


class RouteDecision(BaseModel):
    """An auditable record of a routing decision (SPEC §17)."""

    model_config = ConfigDict(extra="forbid")

    decision_id: str
    request_id: str
    selected_route: SelectedRoute
    predictions: Predictions
    constraints: ConstraintCheck
    reason_codes: list[ReasonCode] = Field(default_factory=list)
    policy: PolicyRef
    exploration: ExplorationInfo = Field(default_factory=ExplorationInfo)
