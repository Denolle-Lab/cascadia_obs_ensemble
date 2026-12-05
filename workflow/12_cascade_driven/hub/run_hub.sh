#!/bin/bash
# Reports hub (D-B124), end to end: b per segment -> curated pages, index, digest, plan -> publish -> link check.
# Usage: bash run_hub.sh [steps]   steps (default all): b check publish links inventory
# Outputs: /wd1/mdenolle_data/paper_plan/cascade_driven/hub/ (b_per_segment_v61.*, inventory.csv, make_hub_log.json,
# link_check.csv); gh-pages reports/ (via publish_hub.sh, under the publish lock).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
M=/home/mdenolle/cascadia_obs_ensemble
export LD_LIBRARY_PATH=$M/.pixi/envs/default/lib OMP_NUM_THREADS=2
PY="nice -n 10 $M/.pixi/envs/default/bin/python"
HUB=${HUB:-/home/mdenolle/wt_hub}
for s in ${1:-b check publish links inventory}; do
  echo "== $s $(date)"
  case $s in
    b)         $PY "$HERE/b_per_segment.py" ;;
    check)     $PY "$HERE/make_hub.py" "$HUB" --check-only ;;
    publish)   bash "$HERE/publish_hub.sh" "$HUB" ;;
    links)     $PY "$HERE/link_check.py" ;;
    inventory) $PY "$HERE/make_hub.py" "$HUB" --inventory-only ;;
    *) echo "unknown step $s"; exit 1 ;;
  esac
done
