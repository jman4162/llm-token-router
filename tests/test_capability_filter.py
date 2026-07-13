"""Capability filter: exact eligible/excluded sets and reason codes (SPEC §12)."""

from __future__ import annotations

from pathlib import Path

from llm_token_router.constraints import capability_filter
from llm_token_router.contracts.enums import DataClass, ExclusionReason, RiskClass
from llm_token_router.contracts.request import (
    CanonicalRequest,
    Requirements,
    TaskSpec,
)
from llm_token_router.registry import load_registry


def _request(**req_kwargs: object) -> CanonicalRequest:
    return CanonicalRequest(
        request_id="req_test",
        task=TaskSpec(family="f", operation="op", risk_class=RiskClass.MEDIUM),
        requirements=Requirements(**req_kwargs),  # type: ignore[arg-type]
    )


def test_long_context_excludes_small_models(models_config: Path) -> None:
    registry = load_registry(models_config)
    request = _request(minimum_context_tokens=70000)
    result = capability_filter(request, registry.enabled_models())

    assert result.eligible_ids == ["standard-hosted-v4", "frontier-reasoning-v4"]
    assert result.excluded["tiny-local-extract-v1"] == [ExclusionReason.INSUFFICIENT_CONTEXT]
    assert result.excluded["general-local-v3"] == [ExclusionReason.INSUFFICIENT_CONTEXT]
    assert result.excluded["code-specialist-v2"] == [ExclusionReason.INSUFFICIENT_CONTEXT]


def test_required_capability_excludes_models_without_it(models_config: Path) -> None:
    registry = load_registry(models_config)
    request = _request(required_capabilities=["tool_calling"])
    result = capability_filter(request, registry.enabled_models())

    # The tiny extraction model has tool_calling disabled.
    assert "tiny-local-extract-v1" in result.excluded
    assert ExclusionReason.MISSING_CAPABILITY in result.excluded["tiny-local-extract-v1"]
    assert "general-local-v3" in result.eligible_ids


def test_vision_modality_requires_vision_capability(models_config: Path) -> None:
    registry = load_registry(models_config)
    request = _request(required_modalities=["text", "vision"])
    result = capability_filter(request, registry.enabled_models())

    assert set(result.eligible_ids) == {"standard-hosted-v4", "frontier-reasoning-v4"}
    assert ExclusionReason.MISSING_MODALITY in result.excluded["code-specialist-v2"]


def test_confidential_data_excludes_models_that_do_not_permit_it(models_config: Path) -> None:
    registry = load_registry(models_config)
    request = _request(data_classification=DataClass.CONFIDENTIAL)
    result = capability_filter(request, registry.enabled_models())

    # Only the two local commodity models declare the 'confidential' data class.
    assert set(result.eligible_ids) == {"tiny-local-extract-v1", "general-local-v3"}
    assert ExclusionReason.DATA_CLASS_NOT_PERMITTED in result.excluded["standard-hosted-v4"]


def test_multiple_reasons_accumulate(models_config: Path) -> None:
    registry = load_registry(models_config)
    request = _request(minimum_context_tokens=70000, data_classification=DataClass.CONFIDENTIAL)
    result = capability_filter(request, registry.enabled_models())

    # code-specialist-v2 fails on both context (65536 < 70000) and data class (no 'confidential').
    reasons = result.excluded["code-specialist-v2"]
    assert ExclusionReason.INSUFFICIENT_CONTEXT in reasons
    assert ExclusionReason.DATA_CLASS_NOT_PERMITTED in reasons


def test_no_requirements_keeps_all_enabled(models_config: Path) -> None:
    registry = load_registry(models_config)
    result = capability_filter(_request(), registry.enabled_models())
    assert len(result.eligible) == len(registry.enabled_models())
    assert result.excluded == {}
