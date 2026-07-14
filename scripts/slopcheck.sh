#!/usr/bin/env bash
# AI-slop check for the project's prose, using slopscore-lint.
#
# Advisory by default (prints findings, exits 0). Pass --strict to gate on high-severity findings,
# which is what CI does when run with --strict.
#
#   scripts/slopcheck.sh            # advisory
#   scripts/slopcheck.sh --strict   # fail on high-severity findings
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STRICT=0
[ "${1:-}" = "--strict" ] && STRICT=1

# Prose we author. Add files here as the project grows.
FILES=(
  README.md
  SPEC.md
  CONTRIBUTING.md
  CHANGELOG.md
  SECURITY.md
  CODE_OF_CONDUCT.md
  docs/index.md
  docs/architecture.md
  docs/evaluation.md
  docs/roadmap.md
)

# Bootstrap a local venv so contributors don't need slopscore-lint globally.
VENV="$ROOT/scripts/.slopvenv"
if [ ! -x "$VENV/bin/slopscore-lint" ]; then
  echo "Bootstrapping slopscore-lint into $VENV ..."
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q slopscore-lint
fi

# Profile + strictness also come from [tool.slopscore] in pyproject.toml; flags here are explicit
# so the script behaves identically outside the repo root.
ARGS=(scan "${FILES[@]}" --profile technical --strictness sensitive)

if [ "$STRICT" -eq 1 ]; then
  "$VENV/bin/slopscore-lint" "${ARGS[@]}" --fail-on high
else
  "$VENV/bin/slopscore-lint" "${ARGS[@]}" || true
fi
