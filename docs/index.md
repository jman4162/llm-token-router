# llm-token-router

Cost-, quality-, latency-, and risk-aware routing for LLM calls and agentic workflows.

`llm-token-router` decides **which model, configuration, and verification strategy** should handle
each model call, so you spend the least money that still completes the task. It is a cost-aware
inference *policy*, not a token-level load balancer and not a provider gateway.

## Where to start

- **[Specification](https://github.com/jman4162/llm-token-router/blob/main/SPEC.md)** — the full
  TokenRouter open spec (§1–35).
- **[Roadmap](roadmap.md)** — what is implemented now and what is planned.
- **[Architecture](architecture.md)** — the two-stage decision and the four system layers.

## Install

```bash
pip install llm-token-router            # core library (pydantic + pyyaml only)
pip install "llm-token-router[service]" # + FastAPI service
pip install "llm-token-router[all]"     # service + ml + telemetry + postgres + litellm
```

## The decision, in one line

> Filter by hard constraints, predict per-model success/cost/latency, choose the cheapest route above
> the quality floor, then validate and escalate when necessary.
