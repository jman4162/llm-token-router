"""Capability and governance filter (SPEC §12).

This is a pure, offline function: given a request and a set of models, it removes every model that
violates a hard requirement and records a structured reason for each exclusion. Hard constraints are
never converted into soft utility penalties.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from llm_token_router.contracts.enums import CapabilityLevel, ExclusionReason
from llm_token_router.contracts.registry import Capabilities, ModelEntry
from llm_token_router.contracts.request import CanonicalRequest

# Named capabilities that map to a boolean flag on ``Capabilities``.
_BOOL_CAPABILITIES: dict[str, str] = {
    "chat": "chat",
    "tool_calling": "tool_calling",
    "parallel_tool_calls": "parallel_tool_calls",
    "structured_output": "structured_output",
    "vision": "vision",
    "audio": "audio",
}

# Modalities beyond plain text map to a boolean capability flag.
_MODALITY_CAPABILITIES: dict[str, str] = {"vision": "vision", "audio": "audio"}


@dataclass(frozen=True)
class FilterResult:
    """The outcome of capability filtering.

    ``eligible`` preserves registry order. ``excluded`` maps each removed model id to the ordered
    list of reasons it failed, so a decision can explain why other models were not chosen.
    """

    eligible: list[ModelEntry] = field(default_factory=list)
    excluded: dict[str, list[ExclusionReason]] = field(default_factory=dict)

    @property
    def eligible_ids(self) -> list[str]:
        return [m.id for m in self.eligible]


def _has_capability(caps: Capabilities, name: str) -> bool:
    """Return whether a named capability is satisfied.

    Boolean flags are checked directly; a level attribute (reasoning, code) counts as present when
    it is above ``none``.
    """
    if name in _BOOL_CAPABILITIES:
        return bool(getattr(caps, _BOOL_CAPABILITIES[name]))
    if name in {"reasoning", "code"}:
        return bool(getattr(caps, name) != CapabilityLevel.NONE)
    # Unknown capability names cannot be satisfied.
    return False


def _reasons_for_exclusion(model: ModelEntry, request: CanonicalRequest) -> list[ExclusionReason]:
    """Collect every reason ``model`` fails ``request``; empty means eligible."""
    reasons: list[ExclusionReason] = []
    req = request.requirements

    if not model.policy.enabled:
        reasons.append(ExclusionReason.MODEL_DISABLED)

    if model.limits.context_tokens < req.minimum_context_tokens:
        reasons.append(ExclusionReason.INSUFFICIENT_CONTEXT)

    for capability in req.required_capabilities:
        if not _has_capability(model.capabilities, capability):
            reasons.append(ExclusionReason.MISSING_CAPABILITY)
            break

    for modality in req.required_modalities:
        if modality == "text":
            continue
        flag = _MODALITY_CAPABILITIES.get(modality)
        if flag is None or not getattr(model.capabilities, flag):
            reasons.append(ExclusionReason.MISSING_MODALITY)
            break

    if req.data_classification not in model.governance.data_classes:
        reasons.append(ExclusionReason.DATA_CLASS_NOT_PERMITTED)

    if req.allowed_regions and not set(req.allowed_regions) & set(model.governance.regions):
        reasons.append(ExclusionReason.REGION_NOT_PERMITTED)

    if model.provider in req.denied_providers:
        reasons.append(ExclusionReason.PROVIDER_DENIED)

    if req.allowed_providers and model.provider not in req.allowed_providers:
        reasons.append(ExclusionReason.PROVIDER_NOT_ALLOWED)

    if (
        req.maximum_latency_ms is not None
        and model.performance.expected_ttft_ms > req.maximum_latency_ms
    ):
        reasons.append(ExclusionReason.LATENCY_INFEASIBLE)

    return reasons


def capability_filter(request: CanonicalRequest, models: list[ModelEntry]) -> FilterResult:
    """Remove models that violate any hard requirement (SPEC §12).

    Returns eligible models in registry order plus, for each excluded model, the reasons it failed.
    """
    result = FilterResult()
    for model in models:
        reasons = _reasons_for_exclusion(model, request)
        if reasons:
            result.excluded[model.id] = reasons
        else:
            result.eligible.append(model)
    return result
