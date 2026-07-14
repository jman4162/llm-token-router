# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims to follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) once it reaches 1.0.

## [Unreleased]

### Added
- Initial project scaffold: `SPEC.md`, src-layout package, `pyproject.toml` (hatchling), CI, docs.
- Pydantic contracts for the canonical request, route decision, model registry entry, objective
  profile, and training record (SPEC §9, §17, §10, §18, §19).
- Capability + governance filter with structured exclusion reason codes (SPEC §12).
- Expected-cost estimator including retries and escalation (SPEC §5, §11).
- `ModelAdapter` protocol and a deterministic `FakeAdapter` for offline testing.
- Model registry loader/validator and example configs.
- Constrained cheapest-feasible optimizer and a deterministic rule router (SPEC §7, §14.1).
- Beta-posterior historical success predictor with an outcome store (JSONL + in-memory) and a
  `calibration_established` flag; declared per-model priors in `configs/priors.example.yaml`
  (SPEC §14.4, §19, §21).
- End-to-end `Router.route` (full `RouteDecision`) and `Router.execute` (one-step cascade with
  validator-driven acceptance/escalation, outcome recording) (SPEC §15, §16).
- FastAPI `/v1/route` (full decision, with 409/422 error mapping) and `/v1/feedback` (SPEC §29).
- AI-slop check tooling (`scripts/slopcheck.sh`, advisory Prose CI job, `[tool.slopscore]`).
- Offline evaluation harness (`llm_token_router.evaluation`, `tokenrouter evaluate`): SPEC §22
  baselines + oracle over a ground-truth outcome matrix; cost-per-success, regret, and Pareto
  reporting; a cold/warm replay mode; a synthetic fixture generator and `docs/evaluation.md`
  (SPEC §22-24).
- Phased implementation roadmap (`docs/roadmap.md`).

### Not yet implemented
- Learned/gradient-boosted success predictor, kNN similarity router.
- Calibration reporting (ECE/Brier/isotonic), offline-replay evaluation with the §22 baselines.
- Postgres outcome store, real provider adapters (LiteLLM/vLLM), workflow/trajectory-level routing.

See `docs/roadmap.md` for the plan.
