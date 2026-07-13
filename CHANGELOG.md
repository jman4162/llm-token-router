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
- Phased implementation roadmap (`docs/roadmap.md`).

### Not yet implemented
- Learned success predictors, kNN similarity router, constrained optimizer, cascade orchestration.
- FastAPI endpoints beyond health.
- Calibration, offline-replay evaluation, outcome persistence.

See `docs/roadmap.md` for the plan.
