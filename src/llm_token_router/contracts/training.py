"""Router training record schema (SPEC §19)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class QualityLabel(BaseModel):
    """Outcome label for a completed call (SPEC §19, §20)."""

    task_success: bool
    score: float | None = None
    grader_ids: list[str] = Field(default_factory=list)


class Economics(BaseModel):
    """Realized token usage and cost for a call."""

    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0


class Latency(BaseModel):
    """Realized latency for a call."""

    time_to_first_token_ms: int | None = None
    total_ms: int | None = None


class Execution(BaseModel):
    """Realized execution counters for a call."""

    retry_count: int = 0
    tool_call_count: int = 0
    escalated: bool = False


class PolicyOutcome(BaseModel):
    """Policy metadata needed for counterfactual evaluation (SPEC §19, §24)."""

    policy_version: str
    selection_probability: float | None = None
    exploration: bool = False


class TrainingRecord(BaseModel):
    """One labeled routing outcome for offline training and evaluation (SPEC §19)."""

    request_features: dict[str, Any] = Field(default_factory=dict)
    model_id: str
    route_id: str
    output_reference: str | None = None
    quality: QualityLabel
    economics: Economics = Field(default_factory=Economics)
    latency: Latency = Field(default_factory=Latency)
    execution: Execution = Field(default_factory=Execution)
    policy: PolicyOutcome
