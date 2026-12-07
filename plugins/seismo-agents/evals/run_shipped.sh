#!/usr/bin/env bash
# Run the shipped seismo-agents eval suite (synthetic fixtures, evals/<case>/) and score it.
#
#   bash evals/run_shipped.sh                         # every case, 3 runs per arm, with and without plugin
#   bash evals/run_shipped.sh --case 'depth-chain*'   # extra arguments go to `claude plugin eval`
#   RUNS=1 MAX_COST_USD=5 bash evals/run_shipped.sh --case '*-control'
#
# Environment: CLAUDE_BIN (default: claude), RUNS (3), JUDGE (sonnet), MAX_COST_USD (unset),
# CONCURRENCY (1), SKIP_FIXTURE_CHECK=1 to skip the fixture rebuild check, TRUST=1 to pass
# --trust-plugin (non-interactive runs), KEEP_TEMP=1 to keep run directories and traces (needed to
# list the subagents each run invoked), EVAL_WORK (where the plugin copy lives, see plugin_copy.sh).
#
# Needs: the claude CLI; bubblewrap and socat (most cases grant Bash, which runs in the OS
# sandbox); pixi (fixture check); rsync. The suite runs against a copy of the plugin without .pixi/
# (evals/plugin_copy.sh explains why). Results: evals/results/<UTC timestamp>/ (gitignored):
# run.json (full eval output), aggregate-result.json, report.html, scores.md and scores.json.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLUGIN="$(dirname "$HERE")"
CLAUDE_BIN="${CLAUDE_BIN:-claude}"
RUNS="${RUNS:-3}"
JUDGE="${JUDGE:-sonnet}"
CONCURRENCY="${CONCURRENCY:-1}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$HERE/results/$STAMP"

for tool in bwrap socat rsync; do
  command -v "$tool" >/dev/null 2>&1 || {
    echo "error: $tool not found. Cases that grant Bash run in the OS sandbox, which needs bubblewrap and socat; rsync copies the plugin." >&2
    exit 1; }
done
command -v "$CLAUDE_BIN" >/dev/null 2>&1 || [[ -x "$CLAUDE_BIN" ]] || { echo "error: claude CLI not found (set CLAUDE_BIN)" >&2; exit 1; }

if [[ "${SKIP_FIXTURE_CHECK:-0}" != 1 ]]; then
  echo "checking fixtures (rebuild in a temp dir and compare; about 3 minutes)..."
  (cd "$PLUGIN" && pixi run python evals/fixtures/make_fixtures.py --check) || {
    echo "error: fixtures are stale or graders out of sync: run 'pixi run python evals/fixtures/make_fixtures.py'" >&2
    exit 1; }
  (cd "$PLUGIN" && pixi run python evals/fixtures/make_fixtures_v1.py --check evals/fixtures) || {
    echo "error: v1 fixtures are stale: re-export the v1 cases from REPERE (docs/EVALUATION.md, section 11)" >&2
    exit 1; }
fi

# shellcheck source=plugin_copy.sh
source "$HERE/plugin_copy.sh"
TARGET="$(plugin_copy "$PLUGIN")"
echo "evaluating a copy of the plugin without .pixi/: $TARGET"

mkdir -p "$OUT"
args=(plugin eval "$TARGET" --scaffold --allow-tools Bash Write Edit --judge-model "$JUDGE" --runs "$RUNS"
      --threshold 0 --json "$OUT/run.json" --output-dir "$OUT" --report "$OUT/report.html" --no-publish
      -j "$CONCURRENCY")
[[ -n "${MAX_COST_USD:-}" ]] && args+=(--max-cost-usd "$MAX_COST_USD")
[[ "${TRUST:-0}" == 1 ]] && args+=(--trust-plugin)
[[ "${KEEP_TEMP:-0}" == 1 ]] && args+=(--keep-temp)

echo "running: $CLAUDE_BIN ${args[*]} $*"
set +e
"$CLAUDE_BIN" "${args[@]}" "$@"
status=$?
set -e
echo "claude plugin eval exit code: $status (2 = cost ceiling hit, partial results)"

if [[ -s "$OUT/run.json" ]]; then
  python3 "$HERE/score.py" "$OUT/run.json" --eval-dir evals --json "$OUT/scores.json" | tee "$OUT/scores.md"
else
  echo "no run.json written; nothing to score" >&2
  exit 1
fi
