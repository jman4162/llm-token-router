# Implementation roadmap

This is the phased plan for `llm-token-router`, mapping to the minimum viable release in `SPEC.md`
§32. The guiding constraint: **ship a strong non-learned baseline first, and make every learned
component beat it on held-out traffic before it earns a place.** Recent routing benchmarks
(LLMRouterBench, RouterEval, RouterXBench) find that learned routers frequently fail to beat
well-chosen simple heuristics, and that the gap to an oracle is a model-*selection* (recall) problem,
not a shortage of models in the pool.

## Status legend

- **done**: implemented and tested in this scaffold.
- **partial**: interface exists, implementation stubbed (`NotImplementedError`).
- **planned**: not started.

## v0.1.0 — foundation (this release)

| Area | Item | Status |
| --- | --- | --- |
| Contracts | Pydantic models for request, decision, registry, profile, training (§9, §17, §10, §18, §19) | done |
| Registry | YAML loader + validation, enabled-model query (§10) | done |
| Constraints | Capability + governance filter with structured exclusion reasons (§12) | done |
| Cost | Per-call and expected-route cost incl. retries/escalation (§5, §11) | done |
| Optimizer | Cheapest-feasible selection under quality floor + SLAs (§7) | done |
| Policies | Deterministic rule router (§14.1) | done |
| Adapters | `ModelAdapter` protocol + deterministic `FakeAdapter` | done |
| Service | FastAPI `/health`, `/v1/models`, `/v1/route` (full decision), `/v1/feedback` (§29) | done |
| Validators | JSON-parse + required-fields (§16 steps 1-2) | done |
| Predictors | Beta-posterior historical success predictor with a calibration flag (§14.4, §21) | done |
| Outcome store | JSONL + in-memory stores; per-(model, family) aggregation (§19) | done |
| Cascade | `accept_or_escalate` validator-driven acceptance/escalation (§15, §16) | done |
| Router | `Router.route` full `RouteDecision` + `Router.execute` one-step cascade (§15) | done |
| Features | Basic structural extractor; embeddings deferred (§13) | partial |

**v0.1.x is complete:** the default policy is the non-learned baseline — capability filter, a
Beta-posterior per-model success estimate (declared prior, `calibration_established` flag), a
cheapest-feasible selection, and a validator-driven one-step cascade. Every execution records an
outcome via `/v1/feedback` or `Router.execute`, so the estimate sharpens over time. Any learned
router in v0.2 must beat this baseline on held-out traffic.

## v0.2a — offline evaluation harness (done)

- **Done:** offline harness comparing the router against the §22 baselines (always-cheapest,
  always-strongest, random, prompt-length threshold, task rules) and the oracle upper bound, on a
  synthetic ground-truth outcome matrix. Reports cost per successful task, regret vs oracle, and a
  Pareto view; `--replay` shows the feedback loop lowering cost (§22, §23). `tokenrouter evaluate`
  CLI + `docs/evaluation.md`.
- Still pending here: the kNN baseline (needs embeddings) lands with the learned predictor.

## v0.2b — learned selection and calibration

- Gradient-boosted / scikit-learn per-model success predictor behind the existing interface (`ml`
  extra), measured against the harness above. Target: `P(task success | request, model)`, per model,
  not a single difficulty score.
- kNN similarity router (§14.2) over request embeddings + the outcome store.
- Calibration: isotonic / Platt / temperature scaling, with ECE, Brier, and reliability reporting by
  task family, model, and risk class (§21). Calibration is the bottleneck for cascades — a deferral
  threshold tuned on one workload does not transfer.
- Optional Postgres outcome store (`postgres` extra) (§19).

## v0.3+ — workflow-aware routing

- Step/role-level routing under a **trajectory-level budget** (§8). The strongest lever in the
  literature: route the planner to a frontier model and execution steps to a cheap model, optimizing
  expected cost to complete the *workflow* from the current state rather than the next call greedily.
- Selective abstention / human escalation for high-risk steps (§16, §27).
- Auditable decision + outcome log surfaced via `/v1/feedback` (§29), for governance and
  counterfactual evaluation (§24).
- Optional bounded contextual bandit with recorded propensities (§14.6) — only after reliable
  outcome labels and counterfactual evaluation exist.

## Deferred beyond the current horizon

Parallel routing (§6.4), vLLM adapter, object storage for large outputs, drift monitoring (§26), and
deployment/IaC assets. Tracked in `SPEC.md` §33.

## Design guardrails (apply to every phase)

1. **Small, differentiated pool.** Add a model only when it wins a query cluster the pool currently
   loses. Pool size shows diminishing returns for real (non-oracle) routers.
2. **Per-model calibrated success**, never a single difficulty score. Selection and calibration
   quality is what separates a real router from the oracle.
3. **Cost per verified success**, tied to a pluggable verifier — never per-token price.
4. **Auditability is an output**, not a log side effect. Every decision records the eligible set,
   exclusion reasons, predictions, and policy version.
