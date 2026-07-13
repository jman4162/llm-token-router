"""Export JSON Schemas for the contract models to spec/schemas/.

Run: `uv run python scripts/export_schemas.py`. The generated files are committed so consumers can
validate payloads without importing the package.
"""

from __future__ import annotations

import json
from pathlib import Path

from llm_token_router.contracts import (
    CanonicalRequest,
    ModelEntry,
    ObjectiveProfile,
    RouteDecision,
    TrainingRecord,
)

_MODELS = {
    "canonical_request": CanonicalRequest,
    "route_decision": RouteDecision,
    "model_entry": ModelEntry,
    "objective_profile": ObjectiveProfile,
    "training_record": TrainingRecord,
}


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "spec" / "schemas"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, model in _MODELS.items():
        schema = model.model_json_schema()
        path = out_dir / f"{name}.schema.json"
        path.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path.relative_to(out_dir.parent.parent)}")


if __name__ == "__main__":
    main()
