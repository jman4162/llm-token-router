"""Model registry entry schema (SPEC §10)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from llm_token_router.contracts.enums import CapabilityLevel, DataClass


class Capabilities(BaseModel):
    """Model capability flags and qualitative levels."""

    chat: bool = True
    reasoning: CapabilityLevel = CapabilityLevel.MODERATE
    tool_calling: bool = False
    parallel_tool_calls: bool = False
    structured_output: bool = False
    vision: bool = False
    audio: bool = False
    code: CapabilityLevel = CapabilityLevel.LOW


class Limits(BaseModel):
    """Context and output limits."""

    context_tokens: int
    maximum_output_tokens: int


class Governance(BaseModel):
    """Governance constraints the model deployment satisfies (SPEC §12, §27)."""

    data_classes: list[DataClass] = Field(default_factory=list)
    regions: list[str] = Field(default_factory=list)
    training_on_inputs: bool = False


class Economics(BaseModel):
    """Price components used by the cost estimator (SPEC §11)."""

    input_usd_per_million_tokens: float
    output_usd_per_million_tokens: float
    cached_input_usd_per_million_tokens: float = 0.0
    fixed_request_cost_usd: float = 0.0
    compute_accounting_mode: str = "external"


class Performance(BaseModel):
    """Expected performance characteristics."""

    expected_ttft_ms: int = 0
    expected_output_tokens_per_second: float = 0.0
    availability_target: float = 0.99


class ModelPolicy(BaseModel):
    """Per-model routing policy controls."""

    enabled: bool = True
    maximum_traffic_fraction: float = 1.0
    exploration_eligible: bool = False


class ModelEntry(BaseModel):
    """A versioned registry entry for a logical model (SPEC §10)."""

    model_config = ConfigDict(extra="forbid")

    id: str
    family: str
    provider: str
    model_artifact: str | None = None
    version: str | None = None
    open_weight: bool = False

    capabilities: Capabilities = Field(default_factory=Capabilities)
    limits: Limits
    governance: Governance = Field(default_factory=Governance)
    economics: Economics
    performance: Performance = Field(default_factory=Performance)
    deployment_ids: list[str] = Field(default_factory=list)
    policy: ModelPolicy = Field(default_factory=ModelPolicy)
