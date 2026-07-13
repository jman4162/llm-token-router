# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`llm-token-router` is a cost-, quality-, latency-, and risk-aware **routing policy** for LLM calls
and agentic workflows. It decides which model, configuration, and verification strategy handles each
call, optimizing **cost per verified task success** — not cost per token. It is a decision layer, not
a token-level load balancer and not a provider gateway.

The normative design is in `SPEC.md` (the "TokenRouter" open specification, §1–35). `docs/roadmap.md`
tracks what is implemented vs. planned. `background-info.local.md` is private working notes, gitignored.

## Commands

Uses [uv](https://docs.astral.sh/uv/). Distribution name `llm-token-router`, import `llm_token_router`,
console script `tokenrouter`.

```bash
uv sync --extra dev --extra service --extra ml --extra telemetry  # dev environment (CI uses this)
uv run pytest                     # tests (network is blocked; no test may call a provider)
uv run pytest tests/test_cost.py -k monotonic   # a single test
uv run ruff check . && uv run ruff format --check .   # lint + format
uv run mypy                       # strict types on src/
uv build && uvx twine check dist/*                    # package + metadata
uv run python scripts/export_schemas.py               # regenerate spec/schemas/*.json from contracts
uv run python examples/capability_filtering.py        # runnable demos (no API keys)
tokenrouter validate-config configs/models.example.yaml
tokenrouter serve                 # FastAPI on :8000 (needs the 'service' extra)
```

## Architecture (the big picture)

Two-stage decision (SPEC §12 then §7): **filter** by hard constraints (context, modality, tools,
governance, latency, budget — never traded for price), then **optimize** among survivors by choosing
the cheapest route whose predicted per-model success clears the quality floor, then **validate and
escalate** on failure.

Module map under `src/llm_token_router/`:

- `contracts/` — Pydantic v2 models mirroring the spec schemas. These are the interface; keep them in
  sync with `SPEC.md` and with the round-trip fixtures in `spec/examples/`.
- `constraints/filter.py` — capability + governance filter. Pure, offline, returns eligible models +
  structured `ExclusionReason` codes. **Implemented.**
- `cost/estimator.py` — per-call and expected-route cost incl. retries/escalation (§11). **Implemented.**
- `optimizer/select.py` — cheapest-feasible selection under the quality floor + SLAs (§7). **Implemented.**
- `policies/rules.py` — deterministic rule router (§14.1, the baseline). **Implemented.**
- `policies/{predictors,knn,cascade}.py` — learned success prediction, kNN, cascade orchestration.
  **Stubbed** (`NotImplementedError`) — see roadmap v0.2+.
- `adapters/` — `ModelAdapter` Protocol + deterministic `FakeAdapter` (the test/CI workhorse; no network).
- `router.py` — the `Router` facade. `eligible_routes()` and `rule_target()` work now;
  `route()` runs the filter then raises `NotImplementedError` for the selection step (roadmap v0.1.x).
- `service/app.py` — FastAPI app factory, **import-guarded** behind the `service` extra.

## Invariants to preserve

- **Core stays dependency-light.** Only `pydantic` + `pyyaml` are required. FastAPI, scikit-learn,
  OpenTelemetry, Postgres, and provider SDKs are optional extras behind guarded imports. Nothing in
  the top-level package or `router.py` may import `fastapi`. A dedicated CI job asserts
  `from llm_token_router import Router` works with zero extras — do not break it.
- **Predict per-model success, not a single difficulty score;** optimize cost-per-verified-success;
  keep the model pool small and differentiated. These are load-bearing design commitments (SPEC
  "Design judgments", `docs/roadmap.md`).
- **No real API calls in tests.** `tests/conftest.py` blocks the network; use `FakeAdapter`.
- **Contracts and spec move together.** Editing a schema means editing `SPEC.md`, the contract model,
  and the `spec/examples/` fixture, then rerunning `scripts/export_schemas.py`.

## Writing conventions

Prose, docstrings, and commit/PR text stay concrete and falsifiable — no puffery, no reflexive
vocabulary (delve, crucial, robust, seamless, leverage, showcase), no rule-of-three padding, no
gratuitous em-dashes. State results, don't narrate their significance. Normative spec text follows
RFC 2119 (MUST/SHOULD/MAY) — match that register when editing `SPEC.md`.
