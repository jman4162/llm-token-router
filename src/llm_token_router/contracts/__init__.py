"""Pydantic contract models mirroring the schemas in SPEC.md."""

from __future__ import annotations

from llm_token_router.contracts.decision import (
    ConstraintCheck,
    ExplorationInfo,
    PolicyRef,
    Predictions,
    RouteDecision,
    SelectedRoute,
)
from llm_token_router.contracts.enums import (
    CapabilityLevel,
    DataClass,
    ExclusionReason,
    ReasonCode,
    RiskClass,
)
from llm_token_router.contracts.profiles import ObjectiveProfile, ObjectiveProfiles
from llm_token_router.contracts.registry import (
    Capabilities,
    Economics,
    Governance,
    Limits,
    ModelEntry,
    ModelPolicy,
    Performance,
)
from llm_token_router.contracts.request import (
    BudgetState,
    CanonicalRequest,
    Message,
    Requirements,
    RoutingOptions,
    TaskSpec,
)
from llm_token_router.contracts.training import TrainingRecord

__all__ = [
    "BudgetState",
    "CanonicalRequest",
    "Capabilities",
    "CapabilityLevel",
    "ConstraintCheck",
    "DataClass",
    "Economics",
    "ExclusionReason",
    "ExplorationInfo",
    "Governance",
    "Limits",
    "Message",
    "ModelEntry",
    "ModelPolicy",
    "ObjectiveProfile",
    "ObjectiveProfiles",
    "Performance",
    "PolicyRef",
    "Predictions",
    "ReasonCode",
    "Requirements",
    "RiskClass",
    "RouteDecision",
    "RoutingOptions",
    "SelectedRoute",
    "TaskSpec",
    "TrainingRecord",
]
