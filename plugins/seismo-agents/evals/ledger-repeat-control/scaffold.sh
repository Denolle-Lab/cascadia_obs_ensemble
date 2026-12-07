#!/usr/bin/env bash
# Scaffold for this eval case: stage the synthetic fixture into the run's working directory (cwd).
# Run by `claude plugin eval ... --scaffold`. Fixtures: evals/fixtures/ (make_fixtures_v1.py).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIX="$HERE/../fixtures/ledger_repeat_control"
[[ -d "$FIX" ]] || { echo "missing fixture $FIX (run evals/fixtures/make_fixtures_v1.py)" >&2; exit 1; }
mkdir -p inputs work
cp -R "$FIX"/. inputs/
