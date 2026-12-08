#!/usr/bin/env bash
# Characterization stage: clustering runs of the controls and the v6.1 shared-detection pairing, with the v6.1 code and
# parameters (workflow/06_analysis/v51_clusters_zbz.py, v51_swarms.py). Study 20261207-v4b-downstream, plan EL-030.
# Exploratory (v4B), not gated; v4B is PRIVATE: every output goes to the study folder on /wd1.
# Usage: c_run_zbz.sh <workers>
set -euo pipefail
W=${1:-20}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LD_LIBRARY_PATH=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/lib
PY=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/bin/python
C=/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/characterize
cd /home/mdenolle/wt_v4b_ds/workflow/06_analysis
run() {  # name, catalog, csv, steps
  local name=$1 cat=$2 csv=$3 steps=$4
  mkdir -p "$C/zbz/$name"
  echo "$(date '+%F %T %Z') start $name" >> "$C/logs/c_run_zbz.log"
  ZBZ_CATALOG_CSV="$csv" /usr/bin/time -v taskset -c 12-31 nice -n 10 "$PY" v51_clusters_zbz.py --catalog "$cat" \
    --steps "$steps" --workers "$W" --out "$C/zbz/$name" --big "$C/zbz/$name" \
    > "$C/logs/zbz_$name.log" 2> "$C/logs/zbz_$name.time" && rc=0 || rc=$?
  echo "$(date '+%F %T %Z') done $name exit $rc" >> "$C/logs/c_run_zbz.log"
}
# DBSCAN swarm scan of v4B main (as v6.1 step swarms)
ZBZ_CATALOG_CSV="$C/inputs/v4B_bundle_main.csv" /usr/bin/time -v taskset -c 12-31 nice -n 10 "$PY" v51_swarms.py \
  --catalog v4B > "$C/logs/swarms_main.log" 2> "$C/logs/swarms_main.time" && rc=0 || rc=$?
echo "$(date '+%F %T %Z') done swarms main exit $rc" >> "$C/logs/c_run_zbz.log"
run ctl_noimp v4B "$C/inputs/v4B_bundle_ctl_noimp.csv" main,shuffle,nulls,checks,compare
run ctl_nonew v4B "$C/inputs/v4B_bundle_ctl_nonew.csv" main,shuffle,nulls,checks,compare
run v61_shared v6.1 "$C/inputs/v61_bundle_shared.csv" main,shuffle,nulls,checks,compare
run ctl_noimp_union v4B "$C/inputs/v4B_bundle_ctl_noimp_union.csv" main,shuffle,nulls,checks,compare
echo "$(date '+%F %T %Z') all done" >> "$C/logs/c_run_zbz.log"
