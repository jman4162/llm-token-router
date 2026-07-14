# llm-token-router

Cost-, quality-, latency-, and risk-aware routing for LLM calls and agentic workflows.

`llm-token-router` decides **which model, configuration, and verification strategy** should handle
each model call, so that you spend the least money that still completes the task. It picks the
cheapest route likely to satisfy an explicit task contract, then verifies and escalates only when
the result fails a check.

> **Status:** early alpha (v0.1.0). The non-learned baseline works end-to-end: capability filtering,
> a Beta-posterior success predictor, cheapest-feasible selection, a one-step cascade, and an outcome
> feedback loop. The learned predictor, calibration reporting, and offline evaluation are planned;
> see [`docs/roadmap.md`](docs/roadmap.md). APIs will change before 1.0.

## What it is (and is not)

It **is** a cost-aware inference *policy*: a decision layer that ranks eligible models per request
or per agent step and optimizes **cost per verified task success**, not cost per token.

It is **not** a token-level load balancer. Despite the name it does not route individual generated
tokens between models. It routes requests, agent steps, workflow nodes, retries, verification calls,
and budgets.

It is also **not** a provider gateway or a serving engine. Provider normalization and load balancing
belong to tools like [LiteLLM](https://github.com/BerriAI/litellm); GPU serving and structured
decoding belong to [vLLM](https://github.com/vllm-project/vllm). This project is the routing brain
that sits above them and can drive them through pluggable adapters.

See [`SPEC.md`](SPEC.md) for the full specification.

## How a route is decided

```
Filter by hard constraints  ->  predict success, cost, latency per eligible model
    ->  choose the cheapest route above the quality floor  ->  validate and escalate on failure
```

1. **Filter.** Drop models that cannot satisfy context length, modality, tools, structured output,
   privacy/residency, license, latency, remaining budget, or risk tier. Hard constraints are never
   traded away for a lower price.
2. **Predict.** For each surviving model, estimate the probability it will *succeed on this task*
   (not a single "difficulty" score), plus expected cost and latency, including retries and
   escalation.
3. **Select.** Choose the least-expensive route whose predicted success clears the task's quality
   floor.
4. **Verify and escalate.** Run cheap validators first (schema, tests, tool-arg checks). Escalate to
   a stronger model only when a validator fails or calibrated confidence is low.

## Install

```bash
pip install llm-token-router            # core library, minimal deps (pydantic + pyyaml)
pip install "llm-token-router[service]" # + FastAPI service
pip install "llm-token-router[all]"     # service + ml + telemetry + postgres + litellm
```

| Extra       | Adds                                              |
| ----------- | ------------------------------------------------- |
| `service`   | FastAPI app + uvicorn (`tokenrouter serve`)       |
| `ml`        | scikit-learn / numpy for learned success predictors |
| `telemetry` | OpenTelemetry traces + Prometheus metrics         |
| `postgres`  | SQLAlchemy + asyncpg outcome store                |
| `litellm`   | LiteLLM provider adapter                          |
| `dev`       | pytest, ruff, mypy, pre-commit                    |

## Quickstart

Use it as a library with the built-in deterministic `FakeAdapter` (no API keys needed):

```python
from llm_token_router import Router
from llm_token_router.adapters import FakeAdapter
from llm_token_router.contracts.request import CanonicalRequest, Message, Requirements, TaskSpec
from llm_token_router.validators import RequiredFieldsValidator

router = Router.from_configs(
    "configs/models.example.yaml",
    rules_path="configs/policies.example.yaml",
    priors_path="configs/priors.example.yaml",
    adapter=FakeAdapter(),
    validators=[RequiredFieldsValidator(["answer"])],
)

request = CanonicalRequest(
    request_id="req-1",
    messages=[Message(role="user", content="Return the answer as JSON.")],
    task=TaskSpec(family="qa", operation="answer"),
    requirements=Requirements(minimum_success_probability=0.6),
)

decision = router.route(request)          # auditable RouteDecision: chosen model, cost, reasons
result = router.execute(request)          # runs it, validates, escalates on failure, records outcome
print(decision.selected_route.route_id, result.accepted, result.escalated)
```

See [`examples/`](examples) for runnable scripts (capability filtering, cost-per-success, the
end-to-end cascade with the feedback loop).

## Evaluation

Compare the router against the SPEC §22 baselines and the oracle upper bound on cost per successful
task (see [`docs/evaluation.md`](docs/evaluation.md)):

```bash
uv run python scripts/gen_eval_fixture.py
tokenrouter evaluate benchmarks/eval_fixture.jsonl \
    --models configs/models.example.yaml --priors configs/priors.example.yaml --replay
```

On the (synthetic) fixture the router is the only deployable policy that matches the oracle's success
rate, at roughly a quarter of always-strongest's cost, and the warm replay pass is cheaper than the
cold one as the feedback loop learns. The fixture's labels are synthetic — it demonstrates the
machinery, not real-model quality.

Run the service (requires the `service` extra):

```bash
tokenrouter serve            # uvicorn on :8000
curl localhost:8000/health
```

## Design commitments

These hold across the whole project; see `SPEC.md` and `docs/roadmap.md` for the reasoning.

- **Optimize cost per *verified* success**, tied to a pluggable verifier, never per-token price.
- **Predict per-model calibrated success**, not a single difficulty score. Selection and calibration
  quality, not pool size, is what separates a real router from the oracle upper bound.
- **Keep the model pool small and differentiated** (2–3 tiers). Add a model only when it wins a query
  cluster the current pool loses.
- **Ship a strong non-learned baseline first** (task-family rules + a calibrated cheap→strong
  cascade). Any learned router must beat it on held-out traffic before it earns its place.
- **Auditability is an output.** Every decision records the eligible set, exclusion reasons,
  predictions, and policy version, without exposing hidden model reasoning.

## Development

```bash
uv sync --all-extras
uv run pre-commit install
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

See [`CONTRIBUTING.md`](CONTRIBUTING.md).

## License

[Apache-2.0](LICENSE).
