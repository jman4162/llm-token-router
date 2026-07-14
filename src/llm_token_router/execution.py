"""Execute a routed request through a one-step cascade and record the outcome (SPEC §15, §16).

Runs the initial model, validates cheapest-first, escalates to the planned fallback on a hard
failure, then records one labeled outcome per call so the historical predictor learns from real
results. Realized cost is computed from actual token usage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from llm_token_router.adapters.base import AdapterResponse
from llm_token_router.contracts.decision import RouteDecision
from llm_token_router.contracts.training import (
    Economics,
    Execution,
    PolicyOutcome,
    QualityLabel,
    TrainingRecord,
)
from llm_token_router.cost.estimator import TokenUsage, estimate_call_cost
from llm_token_router.policies.cascade import Disposition, accept_or_escalate
from llm_token_router.validators.basic import ValidationResult

if TYPE_CHECKING:
    from llm_token_router.contracts.request import CanonicalRequest
    from llm_token_router.router import Router


@dataclass
class ExecutionResult:
    """The outcome of executing a routed request (SPEC §15)."""

    decision: RouteDecision
    response: AdapterResponse
    model_id: str
    accepted: bool
    escalated: bool
    realized_cost_usd: float
    validations: list[ValidationResult] = field(default_factory=list)


def _call_cost(router: Router, model_id: str, response: AdapterResponse) -> float:
    model = router.registry.get(model_id)
    usage = TokenUsage(
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        cached_input_tokens=response.cached_input_tokens,
    )
    return estimate_call_cost(model, usage)


def _record(
    router: Router,
    request_family: str,
    model_id: str,
    route_id: str,
    response: AdapterResponse,
    *,
    success: bool,
    escalated: bool,
    cost_usd: float,
) -> None:
    router.outcome_store.record(
        TrainingRecord(
            model_id=model_id,
            route_id=route_id,
            request_features={"task_family": request_family},
            quality=QualityLabel(task_success=success, grader_ids=["validators"]),
            economics=Economics(
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                cost_usd=cost_usd,
            ),
            execution=Execution(escalated=escalated),
            policy=PolicyOutcome(policy_version=router.policy_version),
        )
    )


def execute_request(router: Router, request: CanonicalRequest) -> ExecutionResult:
    """Route, run, validate, escalate on failure, and record outcomes (SPEC §15, §16)."""
    if router.adapter is None:
        raise RuntimeError("Router.execute requires an adapter; construct Router(adapter=...).")

    decision = router.route(request)
    route_id = decision.selected_route.route_id
    family = request.task.family

    # Initial call.
    initial_id = decision.selected_route.initial_model_id
    response = router.adapter.generate(initial_id, request)
    disposition, validations = accept_or_escalate(response, router.validators)
    cost = _call_cost(router, initial_id, response)
    _record(
        router,
        family,
        initial_id,
        route_id,
        response,
        success=disposition == Disposition.ACCEPT,
        escalated=False,
        cost_usd=cost,
    )

    final_id = initial_id
    escalated = False
    realized_cost = cost

    # One-step escalation to the planned fallback on a hard failure.
    if disposition == Disposition.ESCALATE and decision.selected_route.fallback_route_ids:
        final_id = decision.selected_route.fallback_route_ids[0]
        response = router.adapter.generate(final_id, request)
        disposition, more = accept_or_escalate(response, router.validators)
        validations = validations + more
        fallback_cost = _call_cost(router, final_id, response)
        realized_cost += fallback_cost
        escalated = True
        _record(
            router,
            family,
            final_id,
            route_id,
            response,
            success=disposition == Disposition.ACCEPT,
            escalated=True,
            cost_usd=fallback_cost,
        )

    return ExecutionResult(
        decision=decision,
        response=response,
        model_id=final_id,
        accepted=disposition == Disposition.ACCEPT,
        escalated=escalated,
        realized_cost_usd=realized_cost,
        validations=validations,
    )
