# Contributing

Thanks for your interest in `llm-token-router`. This project is early — issues, design discussion,
and PRs are all welcome.

## Development setup

The project uses [uv](https://docs.astral.sh/uv/) for environment and dependency management.

```bash
git clone https://github.com/jman4162/llm-token-router
cd llm-token-router
uv sync --all-extras
uv run pre-commit install
```

## Checks

Everything CI runs, you can run locally:

```bash
uv run pytest --cov            # tests; must not make real network calls
uv run ruff check .            # lint
uv run ruff format --check .   # formatting
uv run mypy                    # types (strict on src/)
```

`uv.lock` is committed so the dev environment is reproducible. The published package still resolves
against the version ranges in `pyproject.toml`.

## Ground rules

- **No paid API calls in tests.** CI blocks the network. Use `FakeAdapter` (a deterministic,
  programmable model adapter) for anything that would otherwise call a provider. Capability
  filtering and cost estimation are pure and offline by design — test them directly.
- **Core stays dependency-light.** Anything that needs FastAPI, scikit-learn, OpenTelemetry, a
  database, or a provider SDK goes behind an optional extra and a guarded import. `from
  llm_token_router import Router` must work with zero extras installed; a CI job enforces this.
- **Contracts are the interface.** The Pydantic models in `llm_token_router/contracts/` mirror the
  schemas in `SPEC.md`. Change the spec and the contract together, and keep the round-trip tests
  against `spec/examples/` green.

## Writing style

Documentation, docstrings, and commit messages should be concrete and falsifiable. Avoid puffery
and filler; state what the code does and what a result is, not why it matters. Normative text in
`SPEC.md` follows RFC 2119 (MUST / SHOULD / MAY) — match that register when editing the spec.

## Commits and PRs

- Keep commits focused; explain the "why" in the body when it isn't obvious.
- Reference the relevant `SPEC.md` section (e.g. "§12 capability filter") when implementing a
  specified behavior.
- Note any spec deviation explicitly in the PR description.
