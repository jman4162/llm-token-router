"""Estimate the cost and latency of running a request on a candidate model (SPEC §5, §11).

Bridges the request and registry economics/performance into the numbers the optimizer consumes.
Pure and offline: token counts come from the structural feature extractor, price from the registry.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_token_router.contracts.registry import ModelEntry
from llm_token_router.contracts.request import CanonicalRequest
from llm_token_router.cost.estimator import TokenUsage, estimate_call_cost
from llm_token_router.features.extractor import BasicFeatureExtractor

DEFAULT_OUTPUT_TOKENS = 512


@dataclass(frozen=True)
class CandidateCost:
    """Estimated cost and latency of a single call to a candidate model."""

    cost_usd: float
    latency_ms: int
    usage: TokenUsage


def estimate_tokens(request: CanonicalRequest, output_tokens: int) -> TokenUsage:
    """Estimate token usage: input from the request, output from a caller-supplied budget."""
    features = BasicFeatureExtractor().extract(request)
    return TokenUsage(input_tokens=features.token_count, output_tokens=output_tokens)


def estimate_latency_ms(model: ModelEntry, output_tokens: int) -> int:
    """Estimate latency as TTFT plus generation time at the model's throughput (SPEC §13)."""
    perf = model.performance
    if perf.expected_output_tokens_per_second > 0:
        generation_ms = int(output_tokens / perf.expected_output_tokens_per_second * 1000)
    else:
        generation_ms = 0
    return perf.expected_ttft_ms + generation_ms


def estimate_candidate(
    model: ModelEntry,
    request: CanonicalRequest,
    *,
    output_tokens: int = DEFAULT_OUTPUT_TOKENS,
) -> CandidateCost:
    """Estimate cost and latency for running ``request`` on ``model`` (SPEC §11)."""
    usage = estimate_tokens(request, output_tokens)
    return CandidateCost(
        cost_usd=estimate_call_cost(model, usage),
        latency_ms=estimate_latency_ms(model, usage.output_tokens),
        usage=usage,
    )
