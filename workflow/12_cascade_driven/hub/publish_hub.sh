#!/bin/bash
# Publish the curated reports hub (D-B124) to gh-pages under the shared publish lock.
# Steps, all inside flock /wd1/mdenolle_data/tomo_v1/publish.lock:
#   fetch origin gh-pages; stop if another session changed a page this script manages since BASE (index.html excepted:
#   its foreign rows are carried over); check out origin/gh-pages detached in the hub worktree; run make_hub.py;
#   commit; push HEAD:gh-pages.
# Usage: bash publish_hub.sh [hub worktree, default /home/mdenolle/wt_hub] ["commit message"]
set -euo pipefail
HUB=${1:-/home/mdenolle/wt_hub}
MSG=${2:-"Reports hub (D-B124): names, status labels, What-we-learned blocks, b per segment, digest, paper plan"}
HERE="$(cd "$(dirname "$0")" && pwd)"
M=/home/mdenolle/cascadia_obs_ensemble
export LD_LIBRARY_PATH=$M/.pixi/envs/default/lib
PY=$M/.pixi/envs/default/bin/python
BASE=$($PY -c "import sys; sys.path.insert(0, '$HERE'); import hub_spec; print(hub_spec.BASE)")
MANAGED=$($PY -c "import sys; sys.path.insert(0, '$HERE'); import hub_spec; print(' '.join('reports/' + p for p in hub_spec.REPORTS))")
(
  flock -w 1800 9 || { echo "could not get the publish lock"; exit 1; }
  cd "$HUB"
  git fetch -q origin gh-pages
  # commits since BASE that touch a managed page and were not made by this script (subject "Reports hub (D-B124)...")
  others=$(git log --format='%h %s' "$BASE"..origin/gh-pages -- $MANAGED | grep -v ' Reports hub (D-B124)' || true)
  if [ -n "$others" ]; then echo "managed pages changed by other commits since $BASE:"; echo "$others"; exit 2; fi
  git checkout -q -f --detach origin/gh-pages
  git clean -fdq -- reports/hub_figs reports/digest.html reports/cascade_plan.html reports/b_per_segment.html
  $PY "$HERE/make_hub.py" "$HUB"
  git add -A reports
  if git diff --cached --quiet; then echo "nothing to publish"; exit 0; fi
  git commit -q -m "$MSG

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  git push -q origin HEAD:gh-pages
  echo "pushed $(git rev-parse --short HEAD) at $(date '+%Y-%m-%d %H:%M %Z')"
) 9>/wd1/mdenolle_data/tomo_v1/publish.lock
