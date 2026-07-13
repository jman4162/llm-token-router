"""Routing policy types (SPEC §14).

Implemented: the deterministic rule router (§14.1) — part of the strong non-learned baseline.
Stubbed for later releases: kNN similarity (§14.2), learned per-model success predictors (§14.4),
and cascade orchestration (§14.7, §15). See docs/roadmap.md.
"""

from __future__ import annotations

from llm_token_router.policies.rules import Rule, RuleRouter

__all__ = ["Rule", "RuleRouter"]
