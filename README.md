# llm-token-router

Cost-, quality-, latency-, and risk-aware routing for LLM calls and agentic workflows.

`llm-token-router` decides **which model, configuration, and verification strategy** should handle
each model call, so that you spend the least money that still completes the task. It picks the
cheapest route likely to satisfy an explicit task contract, then verifies and escalates only when
the result fails a check.

> **Status:** early alpha (v0.1.0). The contracts, capability filter, and cost model are
> implemented and tested. The learned predictors, cascade orchestration, and service endpoints are
> stubbed — see [`docs/roadmap.md`](docs/roadmap.md). APIs will change before 1.0.

## What it is — and what it is not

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
   (not a single "difficulty" score), plus expected cost and latency — including retries and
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
from llm_token_router.registry import load_registry
from llm_token_router.adapters import FakeAdapter

registry = load_registry("configs/models.example.yaml")
router = Router(registry=registry, adapter=FakeAdapter())

# route() returns an auditable decision (see llm_token_router.contracts.RouteDecision)
# Full end-to-end routing lands across v0.1.x — see docs/roadmap.md.
```

Run the service (requires the `service` extra):

```bash
tokenrouter serve            # uvicorn on :8000
curl localhost:8000/health
```

## Design commitments

These hold across the whole project; see `SPEC.md` and `docs/roadmap.md` for the reasoning.

- **Optimize cost per *verified* success**, tied to a pluggable verifier — never per-token price.
- **Predict per-model calibrated success**, not a single difficulty score. Selection and calibration
  quality, not pool size, is what separates a real router from the oracle upper bound.
- **Keep the model pool small and differentiated** (2–3 tiers). Add a model only when it wins a query
  cluster the current pool loses.
- **Ship a strong non-learned baseline first** (task-family rules + a calibrated cheap→strong
  cascade). Any learned router must beat it on held-out traffic before it earns its place.
- **Auditability is an output.** Every decision records the eligible set, exclusion reasons,
  predictions, and policy version — without exposing hidden model reasoning.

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
