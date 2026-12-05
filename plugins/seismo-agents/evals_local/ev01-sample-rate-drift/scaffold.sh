#!/usr/bin/env bash
# Scaffold for a local replay case: copy the staged inputs of this case (built once by
# evals_local/stage_local.py from frozen files under /wd1/mdenolle_data) into the run's cwd.
# Nothing is copied into git. Answer keys are never staged.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../paths.env"
SRC="$STAGING_ROOT/ev01-sample-rate-drift/inputs"
[[ -d "$SRC" && -f "$STAGING_ROOT/ev01-sample-rate-drift/STAGED.json" ]] || {
  echo "case not staged: run evals_local/run_local.sh --stage-only (or stage_local.py ev01-sample-rate-drift)" >&2; exit 1; }
mkdir -p inputs work
cp -R "$SRC"/. inputs/
