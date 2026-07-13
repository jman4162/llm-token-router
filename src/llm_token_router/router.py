"""The :class:`Router` facade wires the routing pipeline together (SPEC §5, §15).

v0.1 implements the non-learned baseline end-to-end: capability filter -> per-model success estimate
(Beta posterior over recorded outcomes) -> cost/latency estimate -> cheapest-feasible selection ->
auditable :class:`RouteDecision`. A mandatory rule short-circuits the optimizer. Execution and the
one-step cascade live in :mod:`llm_token_router.execution`.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from llm_token_router.adapters.base import ModelAdapter
from llm_token_router.constraints.filter import FilterResult, capability_filter
from llm_token_router.contracts.decision import (
    ConstraintCheck,
    PolicyRef,
    Predictions,
    RouteDecision,
    SelectedRoute,
)
from llm_token_router.contracts.enums import ReasonCode
from llm_token_router.contracts.profiles import ObjectiveProfile
from llm_token_router.contracts.registry import ModelEntry
from llm_token_router.contracts.request import CanonicalRequest
from llm_token_router.cost.route_cost import CandidateCost, estimate_candidate
from llm_token_router.errors import NoEligibleRouteError, QualityFloorUnmetError
from llm_token_router.optimizer.select import RoutePrediction, select_cheapest_feasible
from llm_token_router.outcomes.store import InMemoryOutcomeStore, OutcomeStore
from llm_token_router.policies.predictors import (
    HistoricalSuccessPredictor,
    PriorConfig,
    SuccessEstimate,
    SuccessPredictor,
)
from llm_token_router.policies.rules import RuleRouter
from llm_token_router.registry.registry import Registry
from llm_token_router.validators.basic import Validator

if TYPE_CHECKING:
    from llm_token_router.execution import ExecutionResult


@dataclass
class _Candidate:
    """Everything computed for one eligible model during a routing decision."""

    model: ModelEntry
    estimate: SuccessEstimate
    cost: CandidateCost

    def prediction(self) -> RoutePrediction:
        return RoutePrediction(
            model_id=self.model.id,
            p_success=self.estimate.probability,
            expected_cost_usd=self.cost.cost_usd,
            expected_latency_ms=self.cost.latency_ms,
        )


class Router:
    """Selects a route for a request against a model registry (SPEC §15)."""

    def __init__(
        self,
        registry: Registry,
        *,
        adapter: ModelAdapter | None = None,
        rules: RuleRouter | None = None,
        predictor: SuccessPredictor | None = None,
        profiles: dict[str, ObjectiveProfile] | None = None,
        validators: list[Validator] | None = None,
        outcome_store: OutcomeStore | None = None,
        policy_id: str = "default",
        policy_version: str = "0.1.0",
        default_output_tokens: int = 512,
    ) -> None:
        self.registry = registry
        self.adapter = adapter
        self.rules = rules
        self.profiles = dict(profiles or {})
        self.validators = list(validators or [])
        self.outcome_store: OutcomeStore = outcome_store or InMemoryOutcomeStore()
        self.predictor: SuccessPredictor = predictor or HistoricalSuccessPredictor(
            self.outcome_store, PriorConfig()
        )
        self.policy_id = policy_id
        self.policy_version = policy_version
        self.default_output_tokens = default_output_tokens

    # -- convenience constructor -------------------------------------------------------------

    @classmethod
    def from_configs(
        cls,
        models_path: str,
        *,
        rules_path: str | None = None,
        priors_path: str | None = None,
        adapter: ModelAdapter | None = None,
        outcome_store: OutcomeStore | None = None,
        validators: list[Validator] | None = None,
        **kwargs: object,
    ) -> Router:
        """Build a router from config files (models, optional rules and priors)."""
        from llm_token_router.policies.predictors import HistoricalSuccessPredictor, load_priors
        from llm_token_router.policies.rules import Rule, RuleRouter
        from llm_token_router.registry import load_registry

        registry = load_registry(models_path)
        store = outcome_store or InMemoryOutcomeStore()

        rules = None
        if rules_path is not None:
            import yaml

            data = yaml.safe_load(Path(rules_path).read_text(encoding="utf-8"))
            rules = RuleRouter(rules=[Rule(when=r["when"], use=r["use"]) for r in data["rules"]])

        priors = load_priors(priors_path) if priors_path is not None else PriorConfig()
        predictor = HistoricalSuccessPredictor(store, priors)

        return cls(
            registry,
            adapter=adapter,
            rules=rules,
            predictor=predictor,
            outcome_store=store,
            validators=validators,
            **kwargs,  # type: ignore[arg-type]
        )

    # -- read-only steps ---------------------------------------------------------------------

    def eligible_routes(self, request: CanonicalRequest) -> FilterResult:
        """Return models that satisfy every hard constraint, plus exclusion reasons (SPEC §12)."""
        return capability_filter(request, self.registry.enabled_models())

    def rule_target(self, request: CanonicalRequest) -> str | None:
        """Return the model id chosen by a mandatory rule, if any (SPEC §14.1, §15)."""
        if self.rules is None:
            return None
        return self.rules.match(request)

    # -- the decision ------------------------------------------------------------------------

    def route(self, request: CanonicalRequest) -> RouteDecision:
        """Select a route for ``request`` and return an auditable decision (SPEC §15)."""
        result = self.eligible_routes(request)
        if not result.eligible:
            raise NoEligibleRouteError(
                {mid: [r.value for r in reasons] for mid, reasons in result.excluded.items()}
            )

        candidates = {
            model.id: _Candidate(
                model=model,
                estimate=self.predictor.estimate(request, model),
                cost=estimate_candidate(model, request, output_tokens=self.default_output_tokens),
            )
            for model in result.eligible
        }
        floor, latency_ceiling, cost_ceiling = self._constraints(request)

        # A mandatory rule overrides optimization when its target is eligible (SPEC §15).
        target = self.rule_target(request)
        if target is not None and target in candidates:
            return self._decide(
                request, candidates[target], candidates, floor, latency_ceiling, via_rule=True
            )

        chosen = select_cheapest_feasible(
            [c.prediction() for c in candidates.values()],
            minimum_success_probability=floor,
            maximum_latency_ms=latency_ceiling,
            maximum_cost_usd=cost_ceiling,
        )
        if chosen is None:
            best = max(candidates.values(), key=lambda c: c.estimate.probability)
            raise QualityFloorUnmetError(floor, best.model.id, best.estimate.probability)

        return self._decide(
            request, candidates[chosen.model_id], candidates, floor, latency_ceiling, via_rule=False
        )

    def execute(self, request: CanonicalRequest) -> ExecutionResult:
        """Route, run the initial model, validate, escalate on failure, and record the outcome.

        Requires an ``adapter``. Records one labeled outcome per model call so the historical
        predictor learns from results (SPEC §15, §16, §19).
        """
        from llm_token_router.execution import execute_request

        return execute_request(self, request)

    # -- helpers -----------------------------------------------------------------------------

    def _constraints(self, request: CanonicalRequest) -> tuple[float, int | None, float | None]:
        """Resolve the effective quality floor and SLA ceilings from requirements + profile."""
        req = request.requirements
        floor = req.minimum_success_probability
        latency_ceiling = req.maximum_latency_ms
        profile = self.profiles.get(request.routing.objective_profile)
        if profile is not None:
            floor = max(floor, profile.minimum_success_probability)
            if profile.maximum_latency_ms is not None:
                latency_ceiling = (
                    profile.maximum_latency_ms
                    if latency_ceiling is None
                    else min(latency_ceiling, profile.maximum_latency_ms)
                )
        return floor, latency_ceiling, req.maximum_cost_usd

    def _escalation_target(
        self, chosen: _Candidate, candidates: dict[str, _Candidate]
    ) -> _Candidate | None:
        """Cheapest eligible model that is stronger and more expensive than ``chosen``."""
        stronger = [
            c
            for c in candidates.values()
            if c.cost.cost_usd > chosen.cost.cost_usd
            and c.estimate.probability >= chosen.estimate.probability
        ]
        if not stronger:
            return None
        return min(stronger, key=lambda c: c.cost.cost_usd)

    def _decide(
        self,
        request: CanonicalRequest,
        chosen: _Candidate,
        candidates: dict[str, _Candidate],
        floor: float,
        latency_ceiling: int | None,
        *,
        via_rule: bool,
    ) -> RouteDecision:
        profile = self.profiles.get(request.routing.objective_profile)
        cascade_allowed = request.routing.allow_cascade and (
            profile is None or profile.allow_cascade
        )
        fallback = self._escalation_target(chosen, candidates) if cascade_allowed else None

        p_success = chosen.estimate.probability
        latency_ok = latency_ceiling is None or chosen.cost.latency_ms <= latency_ceiling
        floor_ok = p_success >= floor

        if fallback is not None:
            route_id = f"cascade:{chosen.model.id}->{fallback.model.id}"
            fallback_ids = [fallback.model.id]
            escalation_probability = round(max(0.0, 1.0 - p_success), 4)
            acceptance_policy_id = "validators-v1"
        else:
            route_id = f"direct:{chosen.model.id}"
            fallback_ids = []
            escalation_probability = 0.0
            acceptance_policy_id = None

        reason_codes = [ReasonCode.CAPABILITIES_SATISFIED, ReasonCode.GOVERNANCE_SATISFIED]
        if via_rule:
            reason_codes.append(ReasonCode.MANDATORY_RULE_MATCHED)
        else:
            reason_codes.append(ReasonCode.LOWEST_EXPECTED_COST_AMONG_FEASIBLE)
        if floor_ok:
            reason_codes.append(ReasonCode.QUALITY_THRESHOLD_SATISFIED)
        if latency_ok:
            reason_codes.append(ReasonCode.LATENCY_SLA_SATISFIED)
        if fallback is not None:
            reason_codes.append(ReasonCode.CASCADE_EXPECTED_TO_MEET_QUALITY_FLOOR)
        if not chosen.estimate.calibration_established:
            reason_codes.append(ReasonCode.CALIBRATION_NOT_ESTABLISHED)

        deployment_id = chosen.model.deployment_ids[0] if chosen.model.deployment_ids else None
        return RouteDecision(
            decision_id=f"route_{uuid.uuid4().hex}",
            request_id=request.request_id,
            selected_route=SelectedRoute(
                route_id=route_id,
                initial_model_id=chosen.model.id,
                deployment_id=deployment_id,
                fallback_route_ids=fallback_ids,
                acceptance_policy_id=acceptance_policy_id,
            ),
            predictions=Predictions(
                success_probability=p_success,
                expected_cost_usd=chosen.cost.cost_usd,
                expected_latency_ms=chosen.cost.latency_ms,
                escalation_probability=escalation_probability,
                calibration_established=chosen.estimate.calibration_established,
            ),
            constraints=ConstraintCheck(
                quality_floor_satisfied=floor_ok,
                latency_sla_satisfied=latency_ok,
                governance_satisfied=True,
            ),
            reason_codes=reason_codes,
            policy=PolicyRef(policy_id=self.policy_id, policy_version=self.policy_version),
        )
