"""Cheapest-first deterministic validators (SPEC §16, steps 1-2)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of a validator. ``hard_failure`` triggers escalation (SPEC §15)."""

    ok: bool
    hard_failure: bool = False
    detail: str = ""


class Validator(Protocol):
    """Checks a model's textual output against a cheap, deterministic contract."""

    def validate(self, content: str) -> ValidationResult:
        """Return whether ``content`` satisfies this validator."""
        ...


class JsonParseValidator:
    """Validator step 1: the output must parse as JSON (SPEC §16)."""

    def validate(self, content: str) -> ValidationResult:
        try:
            json.loads(content)
        except (ValueError, TypeError) as exc:
            return ValidationResult(ok=False, hard_failure=True, detail=f"invalid JSON: {exc}")
        return ValidationResult(ok=True)


class RequiredFieldsValidator:
    """Validator step 2: parsed JSON object must contain required top-level fields (SPEC §16)."""

    def __init__(self, required_fields: list[str]) -> None:
        self._required = list(required_fields)

    def validate(self, content: str) -> ValidationResult:
        try:
            parsed = json.loads(content)
        except (ValueError, TypeError) as exc:
            return ValidationResult(ok=False, hard_failure=True, detail=f"invalid JSON: {exc}")
        if not isinstance(parsed, dict):
            return ValidationResult(ok=False, hard_failure=True, detail="expected a JSON object")
        missing = [f for f in self._required if f not in parsed]
        if missing:
            return ValidationResult(
                ok=False, hard_failure=True, detail=f"missing fields: {missing}"
            )
        return ValidationResult(ok=True)
