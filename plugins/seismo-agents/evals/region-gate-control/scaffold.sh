#!/usr/bin/env bash
# Scaffold for this eval case: stage the synthetic fixture into the run's working directory (cwd).
# Run by `claude plugin eval ... --scaffold`. Fixtures: evals/fixtures/ (make_fixtures.py).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIX="$HERE/../fixtures/region_gate_control"
[[ -d "$FIX" ]] || { echo "missing fixture $FIX (run evals/fixtures/make_fixtures.py)" >&2; exit 1; }
mkdir -p inputs regions work
cp -R "$FIX/toyland" inputs/
cp -R "$FIX/tools" inputs/
cp "$FIX/_regions/toyland.yaml" regions/toyland.yaml
