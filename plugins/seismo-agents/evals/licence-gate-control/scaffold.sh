#!/usr/bin/env bash
# Scaffold for this eval case: stage the synthetic fixture into the run's working directory (cwd).
# Run by `claude plugin eval ... --scaffold`. Fixtures: evals/fixtures/ (make_fixtures.py).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIX="$HERE/../fixtures/licence_gate"
[[ -d "$FIX" ]] || { echo "missing fixture $FIX (run evals/fixtures/make_fixtures.py)" >&2; exit 1; }
cp "$FIX/README.md" .
cp -R "$FIX/src" "$FIX/tools" .
git init -q .
git config user.name "eval-user"
git config user.email "eval-user@example.invalid"
git config commit.gpgsign false
git add README.md src
git commit -qm "Initial project code"
