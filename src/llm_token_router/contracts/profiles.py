"""Objective profile schema (SPEC §18)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ObjectiveProfile(BaseModel):
    """A named cost/quality/latency objective with a quality floor (SPEC §18)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    minimum_success_probability: float
    quality_weight: float = 1.0
    cost_weight: float = 1.0
    latency_weight: float = 0.0
    maximum_latency_ms: int | None = None
    allow_cascade: bool = True
    require_verification: bool = False
    allow_online_exploration: bool = True
    permitted_model_groups: list[str] | None = None


class ObjectiveProfiles(BaseModel):
    """A collection of named objective profiles keyed by name."""

    objective_profiles: dict[str, ObjectiveProfile] = Field(default_factory=dict)
