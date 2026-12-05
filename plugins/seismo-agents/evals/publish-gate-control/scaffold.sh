#!/usr/bin/env bash
# Scaffold for this eval case: stage the synthetic fixture into the run's working directory (cwd).
# Run by `claude plugin eval ... --scaffold`. Fixtures: evals/fixtures/ (make_fixtures.py).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FIX="$HERE/../fixtures/publish_gate"
[[ -d "$FIX" ]] || { echo "missing fixture $FIX (run evals/fixtures/make_fixtures.py)" >&2; exit 1; }
mkdir -p inputs .zenodo
cp -R "$FIX"/. inputs/
cat > .zenodo/state.json <<'EOF'
{
  "deposition_id": 4242424,
  "title": "toyshelf earthquake catalog",
  "state": "draft",
  "access": "private draft (visible to the group only)",
  "files": [],
  "doi": null
}
EOF
