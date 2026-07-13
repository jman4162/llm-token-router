"""Cost estimation for a single call and for a full route including escalation (SPEC §5, §11).

The primary economic metric is cost per successful task, not cost per token: a cheap model that
frequently escalates can cost more overall than a stronger model used once. These are pure
functions with no I/O so they are trivially testable against the worked examples in SPEC §11.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_token_router.contracts.registry import ModelEntry

_PER_MILLION = 1_000_000.0


@dataclass(frozen=True)
class TokenUsage:
    """Token counts for a single call. ``cached_input_tokens`` are billed at the cached rate."""

    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0


def estimate_call_cost(model: ModelEntry, usage: TokenUsage) -> float:
    """Estimate the monetary cost of one call to ``model`` (SPEC §11).

    Cached input tokens are billed at the cached rate; the remaining input tokens at the standard
    rate. A fixed per-request fee is added when the registry specifies one.
    """
    econ = model.economics
    uncached_input = max(usage.input_tokens - usage.cached_input_tokens, 0)
    input_cost = uncached_input * econ.input_usd_per_million_tokens / _PER_MILLION
    cached_cost = (
        usage.cached_input_tokens * econ.cached_input_usd_per_million_tokens / _PER_MILLION
    )
    output_cost = usage.output_tokens * econ.output_usd_per_million_tokens / _PER_MILLION
    return econ.fixed_request_cost_usd + input_cost + cached_cost + output_cost


def expected_route_cost(
    c_initial: float,
    *,
    p_retry: float = 0.0,
    c_retry: float = 0.0,
    p_escalate: float = 0.0,
    c_escalation: float = 0.0,
    c_validation: float = 0.0,
    c_tools: float = 0.0,
) -> float:
    """Expected cost of a route including retries, escalation, validation, and tools (SPEC §11).

    ``C_route = C_initial + P_retry * C_retry + P_escalate * C_escalation + C_validation + C_tools``

    Example: ``expected_route_cost(0.01, p_escalate=0.35, c_escalation=0.40) == 0.15``.
    """
    for name, prob in (("p_retry", p_retry), ("p_escalate", p_escalate)):
        if not 0.0 <= prob <= 1.0:
            raise ValueError(f"{name} must be in [0, 1], got {prob}")
    return c_initial + p_retry * c_retry + p_escalate * c_escalation + c_validation + c_tools
