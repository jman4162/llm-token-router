"""Shared enumerations used across the contract models."""

from __future__ import annotations

from enum import Enum


class RiskClass(str, Enum):
    """Risk tier of a request; higher tiers restrict eligible routes (SPEC §12, §27)."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class DataClass(str, Enum):
    """Data classification of the request payload (SPEC §12)."""

    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"


class CapabilityLevel(str, Enum):
    """Qualitative capability level for a model attribute such as reasoning or code."""

    NONE = "none"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"


class ExclusionReason(str, Enum):
    """Structured reason a model was removed by the capability filter (SPEC §12, §17)."""

    MODEL_DISABLED = "MODEL_DISABLED"
    INSUFFICIENT_CONTEXT = "INSUFFICIENT_CONTEXT"
    OUTPUT_LIMIT_TOO_LOW = "OUTPUT_LIMIT_TOO_LOW"
    MISSING_CAPABILITY = "MISSING_CAPABILITY"
    MISSING_MODALITY = "MISSING_MODALITY"
    DATA_CLASS_NOT_PERMITTED = "DATA_CLASS_NOT_PERMITTED"
    REGION_NOT_PERMITTED = "REGION_NOT_PERMITTED"
    PROVIDER_DENIED = "PROVIDER_DENIED"
    PROVIDER_NOT_ALLOWED = "PROVIDER_NOT_ALLOWED"
    LATENCY_INFEASIBLE = "LATENCY_INFEASIBLE"


class ReasonCode(str, Enum):
    """Structured reason code attached to a route decision (SPEC §17)."""

    CAPABILITIES_SATISFIED = "CAPABILITIES_SATISFIED"
    GOVERNANCE_SATISFIED = "GOVERNANCE_SATISFIED"
    QUALITY_THRESHOLD_SATISFIED = "QUALITY_THRESHOLD_SATISFIED"
    LATENCY_SLA_SATISFIED = "LATENCY_SLA_SATISFIED"
    LOWEST_EXPECTED_COST_AMONG_FEASIBLE = "LOWEST_EXPECTED_COST_AMONG_FEASIBLE"
    CASCADE_EXPECTED_TO_MEET_QUALITY_FLOOR = "CASCADE_EXPECTED_TO_MEET_QUALITY_FLOOR"
    MANDATORY_RULE_MATCHED = "MANDATORY_RULE_MATCHED"
    CALIBRATION_NOT_ESTABLISHED = "CALIBRATION_NOT_ESTABLISHED"
    FAIL_SAFE_ROUTE = "FAIL_SAFE_ROUTE"
