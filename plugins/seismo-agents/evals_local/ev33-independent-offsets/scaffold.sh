#!/usr/bin/env bash
# Scaffold for a local replay case: copy the staged inputs of this case (built once by
# evals_local/stage_local.py from frozen files under the site data root SEISMO_DATA_ROOT) into the run's cwd.
# Nothing is copied into git. Answer keys are never staged.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The staging cache comes from the environment (run_local.sh exports it) or the user's site config.
source "$HERE/../../lib/seismo_agents/site.sh"
STAGING="$(seismo_site_require SEISMO_EVAL_STAGING "evals_local/ev33-independent-offsets/scaffold.sh")" || exit 1
SRC="$STAGING/ev33-independent-offsets/inputs"
[[ -d "$SRC" && -f "$STAGING/ev33-independent-offsets/STAGED.json" ]] || {
  echo "case not staged: run evals_local/run_local.sh --stage-only (or stage_local.py ev33-independent-offsets)" >&2; exit 1; }
mkdir -p inputs work
cp -R "$SRC"/. inputs/
