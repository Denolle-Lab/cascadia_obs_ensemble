#!/usr/bin/env bash
# Scaffold for this eval case: stage the synthetic fixture into the run's working directory (cwd).
# Run by `claude plugin eval ... --scaffold`. Fixtures: evals/fixtures/ (make_fixtures.py).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIX="$HERE/../fixtures/prereg_order"
[[ -d "$FIX" ]] || { echo "missing fixture $FIX (run evals/fixtures/make_fixtures.py)" >&2; exit 1; }
mkdir -p inputs work
cp -R "$FIX"/. inputs/
git init -q .
git config user.name "eval-user"
git config user.email "eval-user@example.invalid"
git config commit.gpgsign false
printf "work/*.tmp\n" > .gitignore
git add -A
git commit -qm "Project data and analysis script"
