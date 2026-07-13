# Architecture

## Two-stage decision

The router decides in two stages (SPEC §12, §7):

1. **Filter by hard constraints.** Remove every model that cannot satisfy context length, modality,
   tools, structured output, privacy/residency, license, latency, remaining budget, or risk tier.
   These are never traded away for a lower price. Implemented in
   `llm_token_router.constraints.capability_filter`.
2. **Optimize among survivors.** Predict per-model success, cost, and latency (including retries and
   escalation), then choose the least-expensive route whose predicted success clears the quality
   floor. The selection step is `llm_token_router.optimizer.select_cheapest_feasible`; the
   predictions that feed it are stubbed pending v0.2 (see [roadmap](roadmap.md)).

```text
Filter by hard constraints
    -> predict success, cost, latency per eligible model
        -> choose cheapest route above the quality floor
            -> validate and escalate on failure
                -> record the outcome, which sharpens the next success estimate
```

## The feedback loop

Success prediction is a Beta posterior over recorded outcomes: `mean = (alpha + successes) /
(alpha + beta + trials)`, with a declared per-model prior (`configs/priors.example.yaml`). With
thin history the estimate is the prior mean and the decision is flagged `calibration_established =
false` (SPEC §21). `Router.execute` and the `/v1/feedback` endpoint append outcomes to an
`OutcomeStore` (JSONL or in-memory), so each run that a model succeeds or fails at moves its
estimate. This is the loop a learned predictor (v0.2) must beat.

## Four system layers

A deployment separates four concerns (SPEC §4). This project owns only the first.

| Layer | Responsibility | Owned by |
| --- | --- | --- |
| Semantic routing | which model + strategy handles a task | **this project** |
| Provider adaptation | canonical request ↔ provider-native formats | LiteLLM / adapters |
| Inference infrastructure | replica selection, batching, GPU scheduling | vLLM / K8s inference ext. |
| Workflow orchestration | agent state, tools, retries, completion | your agent framework |

Keeping the semantic policy distinct from the plumbing is the point: provider normalization and
serving are solved elsewhere, so the value here is the calibration-first, auditable,
cost-per-verified-success decision layer that no existing gateway provides.

## Package map

| Module | Role |
| --- | --- |
| `contracts/` | Pydantic models mirroring the spec schemas |
| `registry/` | load + query versioned model entries (§10) |
| `constraints/` | capability + governance filter (§12) |
| `cost/` | per-call and expected-route cost (§5, §11) |
| `optimizer/` | constrained cheapest-feasible selection (§7) |
| `policies/` | rule router (§14.1); kNN, predictors, cascade (planned) |
| `validators/` | cheapest-first response validators (§16) |
| `adapters/` | `ModelAdapter` protocol + `FakeAdapter` |
| `router.py` | the `Router` facade |
| `service/` | FastAPI app (optional `service` extra) |
