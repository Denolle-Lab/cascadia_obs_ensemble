#!/usr/bin/env bash
# Gate test "Gorda depths" (D-B118): driver. Pre-registration data/paper_plan/ngeo_gates/gorda_depths/RULES.md
# (commit fbdd4c77, 2026-11-30 06:45:58 PST). Stages: checks -> match/offsets/calibration -> decisive runs and
# controls -> Monte Carlo precision rerun (10,000 draws) of flagged computations -> MT/secondary ->
# post-verification additions (post-hoc) -> verdict and report.
# A failed known-answer check stops the driver (set -e; ngeo_gorda_checks.py exits 1).
#   bash workflow/11_paper_plan/run_ngeo_gorda.sh [--fetch]
set -euo pipefail
export LD_LIBRARY_PATH=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/lib
PY="nice -n 10 /home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/bin/python"
HERE="$(cd "$(dirname "$0")" && pwd)"
BIG=/wd1/mdenolle_data/paper_plan/ngeo_gates/gorda_depths
mkdir -p "$BIG"
cd "$HERE/../.."
echo "start $(date)"
$PY "$HERE/ngeo_gorda_checks.py"        > "$BIG/checks.log" 2>&1
$PY "$HERE/ngeo_gorda_pairs.py" 1000    > "$BIG/pairs.log" 2>&1
$PY "$HERE/ngeo_gorda_runs.py" 1000     > "$BIG/runs.log" 2>&1
FLAG=$($PY "$HERE/ngeo_gorda_report.py" --flagged)
if [ -n "$FLAG" ]; then
  echo "precision rerun (10,000 draws): $FLAG"
  $PY "$HERE/ngeo_gorda_pairs.py" 10000         > "$BIG/pairs_K10000.log" 2>&1
  $PY "$HERE/ngeo_gorda_runs.py" 10000 "$FLAG"  > "$BIG/runs_K10000.log" 2>&1
fi
$PY "$HERE/ngeo_gorda_mt.py" "$@"       > "$BIG/mt.log" 2>&1
# post-verification additions (post-hoc, RULES section 14; controls 19-20 and descriptive tables; decide nothing)
$PY "$HERE/ngeo_gorda_post.py"          > "$BIG/post.log" 2>&1
$PY "$HERE/ngeo_gorda_report.py"        > "$BIG/report.log" 2>&1
echo "done $(date)"
