#!/usr/bin/env bash
# Run the local replay suite (evals_local/<case>/): real Cascadia failures on frozen project files.
# Site-specific: sources in evals_local/sources.env under roots from the user's site config outside git
# (site.env.example: SEISMO_DATA_ROOT, SEISMO_PROJECT_DATA, SEISMO_EVAL_STAGING, SEISMO_STAGE_PYTHON,
# SEISMO_STAGE_LD_LIBRARY_PATH); inputs staged once outside git by stage_local.py.
#
#   bash evals_local/run_local.sh --stage-only              # stage every case, run nothing
#   bash evals_local/run_local.sh                           # stage what is missing, run, score
#   bash evals_local/run_local.sh --case 'ev14*'            # extra arguments go to `claude plugin eval`
#
# Environment: CLAUDE_BIN (default: claude), RUNS (3), JUDGE (sonnet), MAX_COST_USD (unset),
# CONCURRENCY (1), RESTAGE=1 to rebuild the staging cache, TRUST=1 to pass --trust-plugin,
# KEEP_TEMP=1 to keep run directories and traces (large: each run copies its staged inputs),
# EVAL_WORK (where the plugin copy lives, see evals/plugin_copy.sh).
# Needs bubblewrap and socat (cases grant Bash) and rsync (the suite runs against a copy of the
# plugin without .pixi/). Results: evals_local/results/<UTC timestamp>/.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLUGIN="$(dirname "$HERE")"
# shellcheck source=../lib/seismo_agents/site.sh
source "$PLUGIN/lib/seismo_agents/site.sh"
SEISMO_EVAL_STAGING="$(seismo_site_require SEISMO_EVAL_STAGING "evals_local (staging cache)")" || exit 1
STAGE_PYTHON="$(seismo_site_require SEISMO_STAGE_PYTHON "evals_local (staging Python)")" || exit 1
STAGE_LD_LIBRARY_PATH="$(seismo_site_get SEISMO_STAGE_LD_LIBRARY_PATH 2>/dev/null)" || STAGE_LD_LIBRARY_PATH=""
export SEISMO_EVAL_STAGING   # the scaffolds read it from the environment first
CLAUDE_BIN="${CLAUDE_BIN:-claude}"
RUNS="${RUNS:-3}"
JUDGE="${JUDGE:-sonnet}"
CONCURRENCY="${CONCURRENCY:-1}"

stage_only=0
pass=()
for a in "$@"; do
  if [[ "$a" == "--stage-only" ]]; then stage_only=1; else pass+=("$a"); fi
done

echo "staging local cases into $SEISMO_EVAL_STAGING (outside git; answer keys are never staged)"
force=()
[[ "${RESTAGE:-0}" == 1 ]] && force=(--force)
LD_LIBRARY_PATH="${STAGE_LD_LIBRARY_PATH:+$STAGE_LD_LIBRARY_PATH${LD_LIBRARY_PATH:+:}}${LD_LIBRARY_PATH:-}" \
  "$STAGE_PYTHON" "$HERE/stage_local.py" ${force[@]+"${force[@]}"}
[[ $stage_only == 1 ]] && exit 0

for tool in bwrap socat rsync; do
  command -v "$tool" >/dev/null 2>&1 || {
    echo "error: $tool not found. Cases that grant Bash run in the OS sandbox, which needs bubblewrap and socat; rsync copies the plugin." >&2
    exit 1; }
done

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$HERE/results/$STAMP"
# shellcheck source=../evals/plugin_copy.sh
source "$PLUGIN/evals/plugin_copy.sh"
TARGET="$(plugin_copy "$PLUGIN")"
echo "evaluating a copy of the plugin without .pixi/: $TARGET"
mkdir -p "$OUT"
args=(plugin eval "$TARGET" --eval-dir evals_local --scaffold --allow-tools Bash Write Edit
      --judge-model "$JUDGE" --runs "$RUNS" --threshold 0 --json "$OUT/run.json" --output-dir "$OUT"
      --report "$OUT/report.html" --no-publish -j "$CONCURRENCY")
[[ -n "${MAX_COST_USD:-}" ]] && args+=(--max-cost-usd "$MAX_COST_USD")
[[ "${TRUST:-0}" == 1 ]] && args+=(--trust-plugin)
[[ "${KEEP_TEMP:-0}" == 1 ]] && args+=(--keep-temp)

echo "running: $CLAUDE_BIN ${args[*]} ${pass[*]:-}"
set +e
"$CLAUDE_BIN" "${args[@]}" ${pass[@]+"${pass[@]}"}
status=$?
set -e
echo "claude plugin eval exit code: $status (2 = cost ceiling hit, partial results)"
if [[ -s "$OUT/run.json" ]]; then
  python3 "$PLUGIN/evals/score.py" "$OUT/run.json" --eval-dir evals_local --json "$OUT/scores.json" | tee "$OUT/scores.md"
else
  echo "no run.json written; nothing to score" >&2
  exit 1
fi
