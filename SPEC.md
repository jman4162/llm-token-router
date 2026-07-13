# TokenRouter Open Specification

**Status:** Draft
**Version:** 0.1.0
**License:** Apache-2.0
**Reference implementation:** [`llm-token-router`](https://github.com/jman4162/llm-token-router)
**Purpose:** Cost-, quality-, latency-, and risk-aware routing for LLM calls and agentic workflows

---

## 1. Abstract

TokenRouter is an open specification and reference architecture for selecting the most appropriate
language model, model configuration, inference deployment, and verification strategy for each model
call in an application or agentic workflow.

TokenRouter seeks to minimize the total cost of successfully completing tasks while satisfying
explicit requirements for quality, latency, reliability, privacy, safety, and model capabilities.

Despite its name, TokenRouter does not normally route individual generated tokens among independent
language models. It routes:

* User requests
* Agent steps
* Workflow nodes
* Subtasks
* Retries
* Verification calls
* Escalations
* Token and monetary budgets

A conforming implementation separates semantic model selection from provider adaptation, endpoint
load balancing, model serving, and application orchestration.

Related work supports the premise. RouteLLM learns strong-versus-weak routing from preference data
[[1](#references)], and FrugalGPT demonstrates model cascades that escalate selectively
[[8](#references)]. Newer unified evaluations find that many sophisticated routers do not reliably
beat well-designed simple baselines, that careful model-pool selection matters more than adding many
models, and that a large gap remains between practical routers and an oracle that knows which model
will succeed [[2](#references), [5](#references)].

---

## 2. Design goals

TokenRouter MUST support:

1. Multiple proprietary and open-weight models.
2. Request-level and agent-step-level routing.
3. Explicit quality, cost, latency, and risk objectives.
4. Hard capability and governance constraints.
5. Direct routing and conditional escalation.
6. Versioned, auditable routing policies.
7. Offline evaluation before production deployment.
8. Shadow-mode and controlled online experimentation.
9. Provider-neutral request and response formats.
10. Reproducible route decisions.
11. Per-tenant or per-workflow objective profiles.
12. Model and policy drift monitoring.
13. Structured reason codes without exposing private model reasoning.
14. End-to-end accounting for retries, tools, and verification.

TokenRouter SHOULD:

* Prefer the cheapest route expected to meet the required quality floor.
* Calibrate estimated success probabilities.
* Preserve native provider capabilities when useful.
* Support deterministic graders and application-specific validators.
* Allow route replay using recorded model outputs.
* Expose OpenTelemetry-compatible traces and metrics.
* Fail closed when privacy or governance constraints cannot be satisfied.

TokenRouter MUST NOT assume that:

* Larger models are always better.
* Lower per-token prices imply lower total task cost.
* Prompt length is a sufficient measure of task difficulty.
* A model's self-reported confidence is calibrated.
* One routing policy is optimal for every user or workflow.
* LLM-as-judge scores are equivalent to ground truth.
* A successful HTTP response represents a successful task.

---

## 3. Terminology

### 3.1 Model
A named, versioned model artifact or external model service.

### 3.2 Deployment
A callable instance or endpoint serving a model. Multiple deployments may serve the same model.

### 3.3 Route
A complete execution option, including model, provider or deployment, inference parameters, prompt
template, tool configuration, output schema, verification policy, and fallback sequence.

### 3.4 Router
A policy that selects a route from the eligible route set.

### 3.5 Cascade
A route that first invokes a lower-cost model and conditionally escalates after examining its result.

### 3.6 Workflow state
The information available at an agent decision point, including the original request, prior tool
results, previous model outputs, remaining budget, failures, and node identity.

### 3.7 Success
Satisfaction of an application-defined task contract. Success is not merely syntactically valid
model output.

### 3.8 Quality
A scalar or vector of application-specific outcome measures, such as correctness, completeness,
groundedness, user preference, tool-call validity, or downstream task success.

### 3.9 Commodity model
A relatively inexpensive model suitable for high-volume or lower-complexity work. It may be
open-weight, self-hosted, or externally hosted.

### 3.10 Frontier model
A high-capability model that is relatively expensive, slow, constrained, or operationally scarce.

---

## 4. System boundaries

A TokenRouter deployment consists of four logically separate layers.

### 4.1 Semantic routing layer
Determines which model and execution strategy should handle a task.

### 4.2 Provider adaptation layer
Converts canonical requests to provider-native formats and normalizes responses.

### 4.3 Inference infrastructure layer
Performs replica selection, batching, admission control, caching, and GPU scheduling.

### 4.4 Workflow orchestration layer
Controls agent state, tool execution, branching, retries, and task completion.

These layers MAY be deployed in one process, but their interfaces SHOULD remain separate. The
provider adaptation and inference layers MAY be delegated to existing tools such as LiteLLM (provider
normalization) [[3](#references)] and vLLM (self-hosted serving) [[9](#references)]; neither should
own the semantic routing policy.

---

## 5. Reference architecture

```text
Application or Agent
        |
        v
Canonical Request API
        |
        v
Context and Feature Extractor
        |
        +----------------------+
        |                      |
        v                      v
Capability Filter       Budget and Risk Controller
        |                      |
        +----------+-----------+
                   |
                   v
          Candidate Route Set
                   |
                   v
        Quality/Cost Predictors
                   |
                   v
          Constrained Optimizer
                   |
                   v
        Route Decision and Audit
                   |
                   v
        Provider/Serving Adapter
                   |
                   v
          Model or Model Cascade
                   |
                   v
     Validator / Verifier / Escalator
                   |
                   v
              Response
                   |
                   v
       Telemetry and Outcome Store
                   |
                   v
       Evaluation and Router Training
```

---

## 6. Routing granularity

TokenRouter MUST support routing at the following levels.

### 6.1 Request-level routing
One model handles the complete request. Suitable for chat, classification, summarization, and simple
question answering.

### 6.2 Agent-node routing
Each workflow node may use a different route. Examples: intent classification (small model), planning
(frontier model), retrieval-query generation (small model), code generation (code specialist), test
repair (stronger coding model), final synthesis (mid-tier or frontier model), safety verification
(separately governed verifier).

### 6.3 Cascade routing
A lower-cost model attempts the task first. Its output is accepted, rejected, repaired, or escalated
based on validators and calibrated quality estimates.

### 6.4 Parallel routing
Multiple models run concurrently and a selector chooses or synthesizes their outputs. Parallel
routing SHOULD be reserved for cases where its expected quality benefit exceeds the additional cost.

### 6.5 Workflow configuration routing
The router selects an entire model assignment for a workflow or workflow segment. For example:

```yaml
planner: frontier_reasoning
retriever: commodity_general
executor: specialist_coder
critic: mid_tier_reasoning
synthesizer: frontier_general
```

### 6.6 Mid-generation routing
Routing among independent models during a single generation is outside the core specification.
Implementations MAY support mid-generation cancellation and restart, but MUST record this as a new
model invocation rather than a seamless token-level transfer.

---

## 7. Objective model

For a request `x`, context `s`, and candidate route `r`, the router estimates:

* `P_success(r | x, s)` — probability of task success
* `Q(r | x, s)` — expected quality
* `C(r | x, s)` — expected monetary or compute cost
* `L(r | x, s)` — expected latency
* `F(r | x, s)` — expected reliability penalty
* `R(r | x, s)` — governance or safety risk

A basic utility function is:

```
U(r | x, s) =  w_q * Q(r | x, s)
             - w_c * C(r | x, s)
             - w_l * L(r | x, s)
             - w_f * F(r | x, s)
             - w_r * R(r | x, s)
```

The router selects the eligible route with the highest utility:

```
r* = argmax over r in E(x, s) of U(r | x, s)
```

where `E(x, s)` is the set of routes that satisfy all hard constraints.

For most production applications, a constrained formulation is preferable:

```
minimize    E[ C(r | x, s) ]
subject to  P_success(r | x, s)        >= p_min
            P( L(r | x, s) <= L_max )  >= 1 - eps_L
            R(r | x, s)                <= R_max
```

plus capability, privacy, residency, and availability constraints.

This formulation directly expresses the intended behavior: select the least expensive route likely
to satisfy the task contract.

---

## 8. Agentic objective model

For a workflow trajectory:

```
tau = (s_0, r_0, o_0, s_1, r_1, o_1, ..., s_T)
```

the routing policy SHOULD optimize end-to-end utility rather than the apparent quality of each
isolated call:

```
maximize over policy pi
    E_{tau ~ pi} [ Q_task(tau)
                   - lambda_C * C_total(tau)
                   - lambda_L * L_total(tau)
                   - lambda_R * R_total(tau) ]
```

This prevents locally inexpensive decisions that create expensive downstream rework.

The workflow controller SHOULD track: remaining monetary budget, remaining token budget, remaining
latency budget, number of retries, number of frontier-model calls, tool-call failures, accumulated
uncertainty, and whether final verification remains affordable.

A workflow SHOULD reserve budget for verification and recovery.

---

## 9. Canonical request schema

```json
{
  "request_id": "req_01J...",
  "messages": [
    { "role": "user", "content": "Review this pull request and identify correctness issues." }
  ],
  "task": {
    "family": "software_engineering",
    "operation": "code_review",
    "risk_class": "medium",
    "workflow_name": "pr_review",
    "node_name": "initial_review"
  },
  "requirements": {
    "minimum_success_probability": 0.94,
    "maximum_cost_usd": 0.30,
    "maximum_latency_ms": 45000,
    "required_capabilities": ["tool_calling", "structured_output"],
    "required_modalities": ["text"],
    "minimum_context_tokens": 64000,
    "data_classification": "internal",
    "allowed_regions": ["us-west"],
    "allowed_providers": [],
    "denied_providers": []
  },
  "routing": {
    "strategy": "auto",
    "allow_cascade": true,
    "allow_parallel": false,
    "allow_exploration": false,
    "objective_profile": "quality_balanced",
    "policy_version": "production"
  },
  "budget_state": {
    "workflow_cost_spent_usd": 0.08,
    "workflow_cost_remaining_usd": 0.92,
    "frontier_calls_remaining": 2,
    "retries_remaining": 1
  },
  "tools": [],
  "response_schema": {},
  "metadata": {}
}
```

The caller MAY omit task labels. In that case, the router MAY infer them, but MUST record that they
were inferred.

---

## 10. Model registry

Every model and deployment MUST be represented by a versioned registry entry.

```yaml
models:
  - id: local-commodity-general-v3
    family: commodity_general
    provider: self_hosted
    model_artifact: organization/model-name
    version: sha256:abc123
    open_weight: true

    capabilities:
      chat: true
      reasoning: moderate
      tool_calling: true
      parallel_tool_calls: false
      structured_output: true
      vision: false
      audio: false
      code: moderate

    limits:
      context_tokens: 32768
      maximum_output_tokens: 8192

    governance:
      data_classes: [public, internal, confidential]
      regions: [us-west]
      training_on_inputs: false

    economics:
      input_usd_per_million_tokens: 0.15
      cached_input_usd_per_million_tokens: 0.02
      output_usd_per_million_tokens: 0.40
      fixed_request_cost_usd: 0.0
      compute_accounting_mode: amortized_gpu

    performance:
      expected_ttft_ms: 220
      expected_output_tokens_per_second: 95
      availability_target: 0.995

    deployment_ids: [local-commodity-general-v3-west-a]

    policy:
      enabled: true
      maximum_traffic_fraction: 0.70
      exploration_eligible: true
```

The registry SHOULD distinguish the logical model from its deployments. Historical performance MUST
be tied to exact model, prompt, policy, and deployment versions.

---

## 11. Cost model

The cost estimator MUST attempt to include: input tokens, output tokens, reasoning tokens (when
separately metered), cached and uncached input, fixed request fees, self-hosted GPU time,
idle-capacity allocation policy, tool calls, retrieval calls, verifier calls, retries, escalations,
parallel candidates, failed requests, and network or cross-region charges when material.

Expected route cost is:

```
C_route = C_initial
        + P_retry     * C_retry
        + P_escalate  * C_escalation
        + C_validation
        + C_tools
```

The primary economic metric SHOULD be **cost per successful task**, not cost per token or cost per
call. A cheap model that frequently causes retries may be more expensive than a frontier model used
once. For example, a commodity call costing `$0.01` with a 35% escalation probability to a `$0.40`
frontier model has an expected cost of `0.01 + 0.35 * 0.40 = 0.15`, more than a standard model at
`0.11 + 0.03 * 0.40 = 0.122`.

---

## 12. Capability filtering

Before scoring candidates, the router MUST remove routes that violate hard requirements. Capability
gates include: required modality, context length, output length, structured decoding, tool calling,
specific tool protocol, streaming, citations or grounding support, region, data classification,
provider allowlist, model license, deployment availability, deadline feasibility, tenant policy,
safety tier, and required model version.

Hard constraints MUST NOT be converted into soft utility penalties unless explicitly configured.

If no eligible route remains, the router MUST return a typed routing error or invoke a preapproved
fail-safe route.

---

## 13. Feature extraction

A router MAY use the following pre-execution features.

**Request features:** prompt embedding, token count, language, modality, code presence, mathematical
notation, number of referenced documents, requested output length, required schema complexity, tool
count, task family, user-supplied quality requirement.

**Complexity features:** number of explicit subproblems, need for long-horizon planning, ambiguity,
constraint count, required factual freshness, need for synthesis across sources, need for code
execution, need for self-correction, expected number of workflow steps.

**Operational features:** current endpoint queue, model availability, time to deadline, remaining
workflow budget, cache availability, tenant rate limits.

**Historical features:** success rates for similar requests, model performance by task family, recent
calibration error, failure rate by model version, previous user corrections.

Sensitive features MUST be controlled by an explicit governance policy.

---

## 14. Routing policy types

### 14.1 Rule router
Uses deterministic rules. Recommended as the initial baseline.

```yaml
rules:
  - when: { task.operation: classification, risk_class: low }
    use: commodity-general
  - when: { task.operation: architecture_review }
    use: frontier-reasoning
```

### 14.2 Similarity router
Finds comparable historical requests and uses their observed model outcomes. A k-nearest-neighbor
implementation is a valid baseline.

### 14.3 Classification router
Predicts the best route or model tier. Simple, but may hide the magnitude of differences among
models.

### 14.4 Per-model success predictor
Predicts `P(success | x, s, m)` for every candidate model. This is the preferred learned formulation
because new cost profiles can be applied without retraining the complete classifier.

### 14.5 Pairwise preference router
Predicts whether one model is likely to outperform another for the request.

### 14.6 Contextual bandit router
Selects routes while learning from observed outcomes. Bandit routing MUST use bounded exploration and
MUST record action propensities.

### 14.7 Cascade router
Runs an initial model and estimates whether the resulting response meets the task contract.

### 14.8 Workflow router
Selects models conditional on workflow state and remaining resources.

Implementations MAY combine these policy types.

---

## 15. Recommended hybrid policy

A production reference policy SHOULD follow this sequence.

```python
def route(request, state, registry, policy):
    candidates = capability_filter(
        request=request, state=state, models=registry.enabled_models(),
    )
    if not candidates:
        return fail_safe_decision(request)

    rule_decision = policy.match_mandatory_rule(request, state)
    if rule_decision is not None:
        return rule_decision

    predictions = {
        route.id: {
            "p_success": quality_model.predict(request, state, route),
            "cost": cost_model.predict(request, state, route),
            "latency": latency_model.predict(request, state, route),
            "risk": risk_model.predict(request, state, route),
        }
        for route in candidates
    }

    feasible = enforce_probability_and_sla_constraints(
        candidates, predictions, request.requirements,
    )
    if not feasible:
        feasible = policy.approved_degraded_routes(candidates)

    decision = optimizer.select(feasible, predictions)

    if policy.exploration_allowed(request):
        decision = explorer.maybe_explore(decision, feasible)

    return create_auditable_decision(decision, predictions, policy.version)
```

The initial model output MAY then enter a separate acceptance policy.

```python
def accept_or_escalate(result, route, request, state):
    validation = validators.run(result, request)
    if validation.hard_failure:
        return escalate(route, reason="validator_failure")

    p_acceptable = response_quality_model.predict(
        request=request, result=result, route=route, state=state,
    )
    if p_acceptable < route.acceptance_threshold:
        return escalate(route, reason="low_calibrated_quality")

    return accept(result)
```

---

## 16. Validation and escalation

Validators SHOULD be ordered from cheapest to most expensive:

1. Parse and schema validation
2. Required-field validation
3. Tool-call argument validation
4. Deterministic application checks
5. Citation or evidence checks
6. Unit tests or sandbox execution
7. Specialized classifier
8. LLM-based critic
9. Frontier-model verification
10. Human review

Escalation options include: retry the same model with corrected instructions, repair the response
using a specialist model, reissue the task to a stronger model, ask the stronger model to critique
and revise, run multiple candidates and select, or request human intervention.

The router SHOULD learn separate probabilities for same-model retry success, repair success,
strong-model escalation success, and human escalation likelihood.

---

## 17. Route decision schema

```json
{
  "decision_id": "route_01J...",
  "request_id": "req_01J...",
  "selected_route": {
    "route_id": "commodity-code-then-frontier",
    "initial_model_id": "local-code-v2",
    "deployment_id": "local-code-v2-west-a",
    "fallback_route_ids": ["frontier-code-review-v4"],
    "acceptance_policy_id": "code-review-v3"
  },
  "predictions": {
    "success_probability": 0.956,
    "expected_cost_usd": 0.041,
    "expected_latency_ms": 8200,
    "escalation_probability": 0.17
  },
  "constraints": {
    "quality_floor_satisfied": true,
    "latency_sla_satisfied": true,
    "governance_satisfied": true
  },
  "reason_codes": [
    "CAPABILITIES_SATISFIED",
    "LOWEST_EXPECTED_COST_AMONG_FEASIBLE",
    "CASCADE_EXPECTED_TO_MEET_QUALITY_FLOOR"
  ],
  "policy": {
    "policy_id": "quality-balanced",
    "policy_version": "1.4.2",
    "router_model_version": "router-2026-07-01"
  },
  "exploration": { "is_exploration": false, "selection_probability": 1.0 }
}
```

Reason codes MUST be structured and SHOULD NOT contain hidden chain-of-thought or sensitive prompt
content.

---

## 18. Objective profiles

Implementations SHOULD support named objective profiles.

```yaml
objective_profiles:
  economy:
    minimum_success_probability: 0.85
    quality_weight: 1.0
    cost_weight: 1.0
    latency_weight: 0.2
    allow_cascade: true

  balanced:
    minimum_success_probability: 0.94
    quality_weight: 2.0
    cost_weight: 0.7
    latency_weight: 0.5
    allow_cascade: true

  premium:
    minimum_success_probability: 0.985
    quality_weight: 5.0
    cost_weight: 0.15
    latency_weight: 0.4
    allow_cascade: false

  interactive:
    minimum_success_probability: 0.92
    maximum_latency_ms: 5000
    quality_weight: 1.5
    cost_weight: 0.5
    latency_weight: 2.0

  regulated:
    minimum_success_probability: 0.99
    require_verification: true
    allow_online_exploration: false
    permitted_model_groups: [approved_internal]
```

Profiles SHOULD be explicit rather than inferred from a user's willingness to pay.

---

## 19. Training data

A router training record SHOULD contain:

```json
{
  "request_features": {},
  "model_id": "model-v3",
  "route_id": "route-v7",
  "output_reference": "object://outputs/...",
  "quality": {
    "task_success": true,
    "score": 0.93,
    "grader_ids": ["unit-tests-v5", "human-rubric-v2"]
  },
  "economics": { "input_tokens": 3291, "output_tokens": 742, "reasoning_tokens": 0, "cost_usd": 0.0124 },
  "latency": { "time_to_first_token_ms": 315, "total_ms": 4930 },
  "execution": { "retry_count": 0, "tool_call_count": 2, "escalated": false },
  "policy": { "policy_version": "1.4.2", "selection_probability": 0.08, "exploration": true }
}
```

The training set SHOULD contain outcomes from multiple candidate models for at least a representative
subset of requests. Training only on the model selected by the existing router creates
selective-label bias.

---

## 20. Labeling strategy

Preferred labels, in descending order: deterministic task success, executable tests,
environment-observed downstream success, structured expert review, pairwise human preference,
calibrated model-based grading, weak heuristics.

Examples of strong labels: code passes the hidden test suite, SQL query returns the expected records,
tool call completes the intended action, extracted fields match verified ground truth, customer issue
is resolved without reopening, research claims are supported by cited sources.

LLM graders SHOULD NOT be the sole source of truth for high-risk tasks.

---

## 21. Calibration

Predicted success probabilities SHOULD be calibrated on held-out, recent workload data. Approaches
MAY include isotonic regression, Platt scaling, temperature scaling, conformal risk control, and
per-task threshold calibration.

The router SHOULD report expected calibration error, Brier score, reliability diagrams, and
calibration by task family, by model, by risk class, and under distribution shift.

A 0.95 score MUST be interpreted as an estimated probability only if calibration has been
established.

---

## 22. Offline evaluation

Every router MUST be compared against: always-cheapest model, always-strongest model, random routing,
task-family rules, prompt-length threshold, simple similarity or k-nearest-neighbor router, current
production policy, and oracle routing when a complete outcome matrix is available.

The oracle selects the cheapest successful model for each example. It is an analytical upper bound,
not a deployable policy. Primary evaluation outputs SHOULD be Pareto frontiers rather than one
aggregate score.

---

## 23. Evaluation metrics

**End-to-end:** task success rate, quality score, cost per successful task, total workflow cost,
total workflow latency, human intervention rate.

**Routing:** regret relative to oracle, excess cost relative to cheapest successful route,
strong-model recall, commodity-model acceptance rate, escalation rate, unnecessary escalation rate,
missed escalation rate, route coverage, route entropy, vendor concentration.

**Reliability:** retry rate, fallback rate, timeout rate, tool-call failure rate, schema failure
rate, availability, policy violation rate.

**Calibration:** expected calibration error, Brier score, false-accept rate at each threshold,
false-defer rate, risk-coverage curve.

**Agentic:** number of model calls per task, number of tool calls per task, repeated or redundant
calls, recovery cost after a weak route, planner-to-executor handoff failures, final-verification
failures, fraction of budget spent before final synthesis.

---

## 24. Counterfactual evaluation

Production logs normally reveal only the result of the selected model, not how unselected models
would have performed. Implementations SHOULD obtain counterfactual information through offline replay
across candidate models, shadow execution, randomized exploration, periodic benchmark suites,
importance weighting using logged propensities, and doubly robust estimators.

Online exploration MUST be disabled for tasks where experimental routing could create unacceptable
harm.

---

## 25. Deployment process

A new routing policy SHOULD pass through:

1. **Offline replay** — evaluate using recorded requests and frozen model outputs where available.
2. **Fresh benchmark execution** — run all relevant candidate models against a representative,
   current evaluation set.
3. **Shadow mode** — produce route decisions without affecting the user-visible route.
4. **Limited canary** — route a bounded percentage of eligible, low-risk traffic.
5. **Controlled expansion** — increase traffic only while quality, calibration, cost, and reliability
   remain within limits.
6. **Continuous monitoring** — detect drift in traffic, models, costs, latency, and outcomes.

Every stage MUST have predefined rollback conditions.

---

## 26. Drift management

The system SHOULD monitor input embedding drift, task-family distribution drift, prompt-length drift,
model-version changes, provider behavior changes, cost changes, latency changes, calibration
degradation, task-success degradation, escalation-rate changes, and user-correction changes.

A model update MUST be treated as a new candidate version until equivalence has been demonstrated.
Mutable provider aliases SHOULD NOT be used as the sole model identifier in evaluation records.

---

## 27. Safety and governance

The router MUST NOT lower safety requirements merely because a cheaper model is available.

Routing policy SHOULD account for prompt injection exposure, tool permissions, data exfiltration
risk, data retention policy, provider training policy, geographic residency, model license, tenant
isolation, regulated-data restrictions, required human review, and irreversible actions.

Tool-capable routes SHOULD be selected using both model capability and tool-risk policy.

High-risk action workflows SHOULD separate: (1) proposal, (2) validation, (3) authorization, (4)
execution. These steps MAY use different models, but authorization MUST be enforced outside the
language model.

---

## 28. Observability

Every model call and route decision SHOULD generate traceable events.

```text
workflow
  route.decision
  model.generate
    tool.execute
    validator.run
  route.escalation
  model.generate
  task.evaluate
```

Telemetry SHOULD include request and workflow identifiers, model and deployment versions, policy
version, candidate set, selected route, structured reason codes, predicted success probability,
estimated and actual cost, estimated and actual latency, token usage, cache usage, retry and
escalation information, validator results, and final task outcome. OpenTelemetry's generative-AI
semantic conventions provide standard attributes for this telemetry [[7](#references)].

Prompt and output recording MUST follow data-classification and redaction policies.

---

## 29. API surface

A reference implementation SHOULD provide:

```text
POST /v1/route
POST /v1/chat/completions
POST /v1/responses
POST /v1/evaluate
POST /v1/feedback
GET  /v1/models
GET  /v1/routes
GET  /v1/policies
GET  /health
GET  /metrics
```

* `/v1/route` — returns a route decision without invoking a model.
* `/v1/chat/completions` — routes and executes a chat-style request.
* `/v1/evaluate` — runs an evaluation suite or records evaluation results.
* `/v1/feedback` — records verified outcomes, corrections, or human preferences.

The execution APIs MAY expose an OpenAI-compatible subset, but router-specific metadata SHOULD be
provided in a namespaced field or response header.

---

## 30. Repository structure

The reference implementation uses a `src` layout. The distribution name is `llm-token-router`, the
import package is `llm_token_router`, and the console script is `tokenrouter`.

```text
llm-token-router/
├── LICENSE
├── README.md
├── SPEC.md
├── pyproject.toml
├── src/
│   └── llm_token_router/
│       ├── contracts/     # Pydantic models for the schemas in this spec
│       ├── registry/      # model registry load + validation (§10)
│       ├── constraints/   # capability + governance filter (§12)
│       ├── cost/          # expected-cost estimator (§5, §11)
│       ├── features/      # feature extraction (§13)
│       ├── policies/      # rules, knn, predictors, cascade (§14)
│       ├── optimizer/     # constrained selection (§7)
│       ├── validators/    # cheapest-first validators (§16)
│       ├── adapters/      # ModelAdapter protocol + FakeAdapter (+ optional litellm/vllm)
│       ├── telemetry/     # OpenTelemetry + Prometheus (optional)
│       ├── router.py      # Router facade
│       ├── cli.py         # `tokenrouter` entry point
│       └── service/       # FastAPI app (optional `service` extra)
├── configs/               # models / policies / objectives example YAML
├── spec/                  # exported JSON Schemas and worked examples
├── examples/              # runnable scripts using the FakeAdapter
├── docs/                  # mkdocs site + roadmap
├── tests/
└── benchmarks/            # (deferred)
```

---

## 31. Reference implementation recommendations

The initial implementation favors simplicity: a Python control plane, an asynchronous HTTP framework
(FastAPI), Pydantic and JSON Schema for contracts, and scikit-learn or lightweight gradient-boosted
models for initial predictors. A deep neural router is not required for the first useful release.

Provider normalization (LiteLLM) [[3](#references)], self-hosted serving (vLLM) [[9](#references)],
PostgreSQL for outcome metadata, object storage for large outputs, OpenTelemetry tracing
[[7](#references)], and Prometheus metrics are all supported but are **optional** in a conforming
implementation. In `llm-token-router` they are provided as optional install extras so that a
library-only user pulls a minimal dependency set.

---

## 32. Minimum viable release

The first production-capable release SHOULD include:

1. Three logical model tiers: commodity, standard, frontier.
2. A small, intentionally curated model pool.
3. Capability and governance filters.
4. Task-family rules.
5. Per-model historical success rates.
6. A similarity or gradient-boosted success predictor.
7. Direct and one-step cascade routing.
8. Deterministic validators where available.
9. Cost-per-success evaluation.
10. Shadow mode.
11. Policy versioning and rollback.
12. Complete route-decision telemetry.

It SHOULD NOT initially include unbounded online reinforcement learning, arbitrary multi-agent model
negotiation, per-token cross-model switching, large ensembles, self-modifying routing policies,
fully model-generated governance rules, or frontier-model judges on every commodity-model response.

---

## 33. Advanced extensions

Future implementations MAY support contextual-bandit policy learning, tenant-specific preference
adaptation, joint model and prompt-template selection, joint model and retrieval-policy selection,
dynamic workflow decomposition, model compilation or distillation from repeated routes, cross-workflow
budget allocation, carbon-aware scheduling, on-device-to-cloud escalation, multimodal routing, learned
tool-selection policies, queue-aware semantic routing, dynamic GPU resource allocation, formal policy
verification, and signed route provenance.

---

## 34. Acceptance criteria for version 1.0

TokenRouter 1.0 SHOULD demonstrate, on at least three materially different task families:

* A statistically supported reduction in cost per successful task.
* No material reduction in task success at the declared quality floor.
* Better performance than the always-cheapest and always-frontier baselines.
* Better or equal performance to a simple task-rule baseline.
* Calibrated success estimates.
* Auditable route decisions.
* Reliable policy rollback.
* Reproducible offline evaluation.
* Correct enforcement of capability and governance constraints.
* End-to-end accounting for cascades and retries.

A reduction in nominal token cost alone is not sufficient.

---

## 35. Guiding principle

> Use the least expensive route that is demonstrably capable of satisfying the task contract, while
> preserving enough budget and capability to verify, recover, and complete the overall workflow.

---

## Design judgments

**Use a curated model pool.** Begin with three to five materially different models, not twenty
superficially different ones. A 2026 routing benchmark found diminishing returns from larger pools
and identified model recall — the router failing to select a model that would have succeeded — as the
primary gap to the oracle, rather than pool composition [[5](#references)]. A good initial pool holds
a very small classification/extraction model, a general commodity instruction model, a code or domain
specialist, a standard high-quality model, and a frontier reasoning model. The models should be
complementary, not adjacent sizes from one family.

**Predict success per model, not "difficulty."** A single easy-versus-hard score assumes all models
fail on the same tasks in the same order; they do not. The primary learned target should be
`P(task success | request, workflow state, model, configuration)`. This also lets cost weights and
provider prices change without retraining the full router.

**Combine pre-routing with post-generation validation.** Pre-routing is cheap but limited; the prompt
does not always reveal whether the commodity model will produce a good answer. Post-generation
validation is stronger but costs inference. The right mix is task-dependent: cheap attempt plus
deterministic validation for classification/extraction; compile-and-test for code; stronger
pre-routing for research synthesis where validation is hard; schema validation plus an independent
permission layer for tool execution; strong model plus required verification for high-stakes work.

**Optimize total trajectory cost.** In an agentic workflow, using the cheapest model at every node
can be false economy: a weak planner may create ten unnecessary tool calls and an expensive recovery
sequence. The router must ask what the expected total cost of successfully completing the workflow
from this state is, not which model has the lowest price for the next call. Recent agent-routing work
distinguishes single prompt-level selection from routing intermediate calls in multi-step workflows,
and emphasizes explainability so developers can separate intentional efficiency from budget-driven
quality degradation [[6](#references)].

**Do not start with online reinforcement learning.** An online contextual bandit may eventually help,
but initially it introduces selective-label bias, exploration risk, delayed and noisy rewards, price
nonstationarity, difficult debugging, and harder reproducibility. Start with rules, replay, shadow
decisions, calibrated predictors, and tightly bounded exploration.

**Make auditability a first-class output.** Each decision should return which models were eligible,
which constraints excluded the others, predicted success and cost, policy version, whether the call
was exploratory, and why escalation occurred — without exposing a model's private chain-of-thought.

The practical differentiator is not "send easy prompts to cheap models," which RouteLLM already
demonstrates [[1](#references)]. The stronger contribution is a **workflow-aware, calibration-first,
auditable router that optimizes cost per verified task success rather than nominal token price**.

---

## Related tooling

TokenRouter is a semantic routing policy and deliberately does not reimplement adjacent layers:

* **Provider normalization and load balancing** — LiteLLM, Portkey, OpenRouter.
* **Serving and structured decoding** — vLLM.
* **Serving-aware endpoint selection** — Kubernetes Gateway API Inference Extension
  [[4](#references)].
* **Agent-oriented gateways** — Plano (formerly Arch, katanemo).

A conforming implementation MAY use these as adapters beneath the routing policy but MUST keep the
semantic selection distinct from them.

---

## References

1. Ong et al. *RouteLLM: Learning to Route LLMs with Preference Data.* arXiv:2406.18665.
   <https://arxiv.org/abs/2406.18665>
2. Dekoninck, Baader, Vechev. *A Unified Approach to Routing and Cascading for LLMs.*
   arXiv:2410.10347. <https://arxiv.org/abs/2410.10347>
3. BerriAI. *LiteLLM — unified provider interface and proxy.*
   <https://github.com/BerriAI/litellm>
4. Kubernetes SIG. *Gateway API Inference Extension.*
   <https://gateway-api-inference-extension.sigs.k8s.io/>
5. *LLMRouterBench: A Massive Benchmark and Unified Framework for LLM Routing.* arXiv:2601.07206.
   <https://arxiv.org/abs/2601.07206>
6. Okamoto, Erol, Riedl. *Explainable Model Routing for Agentic Workflows.* arXiv:2604.03527.
   <https://arxiv.org/abs/2604.03527>
7. OpenTelemetry. *Generative-AI semantic conventions.*
   <https://opentelemetry.io/docs/specs/semconv/registry/attributes/gen-ai/>
8. Chen, Zaharia, Zou. *FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving
   Performance.* arXiv:2305.05176. <https://arxiv.org/abs/2305.05176>
9. vLLM project. *vLLM — high-throughput LLM serving with an OpenAI-compatible endpoint.*
   <https://github.com/vllm-project/vllm>
