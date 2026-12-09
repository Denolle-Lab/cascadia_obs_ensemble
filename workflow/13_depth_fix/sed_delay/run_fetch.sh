#!/usr/bin/env bash
# P1 (track P): fetch event windows for the Ps-P stacks, NPROC station groups in parallel (gentle on the archive).
# Resumable: a station whose window file exists is skipped. Markers: $OUT/$MARK.{DONE,FAILED} (MARK env, default
# "fetch", so two fetch runs can share an out dir). KINDS (env, default "local tele") limits the window kinds (P2:
# KINDS=local); INV (env) the inventory; FETCH_ARGS (env) extra p03_psp.py fetch options (P2 calibration:
# "--sel-name events_local_r.csv --exclude-npz win_local.npz --win-name win_local_r.npz").
# Usage: setsid nohup bash run_fetch.sh <stations_csv> <out_dir> [nproc] > log 2>&1 < /dev/null &
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CSV="$1"; OUT="$2"; NPROC="${3:-4}"
ENV=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default
export LD_LIBRARY_PATH="$ENV/lib" PYTHONPATH=/wd1/mdenolle_data/pyext
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
INV="${INV:-$OUT/inventory_pilot.xml}"
MARK="${MARK:-fetch}"
rm -f "$OUT/$MARK.DONE" "$OUT/$MARK.FAILED"
mapfile -t STAS < <(tail -n +2 "$CSV" | cut -d, -f1)
pids=()
for g in $(seq 0 $((NPROC - 1))); do
    grp=""
    for i in "${!STAS[@]}"; do [ $((i % NPROC)) -eq "$g" ] && grp="$grp,${STAS[$i]}"; done
    grp="${grp#,}"
    [ -z "$grp" ] && continue
    ( for kind in ${KINDS:-local tele}; do
          nice -n 15 "$ENV/bin/python" "$HERE/p03_psp.py" fetch --stations-csv "$CSV" --out "$OUT" \
              --kind "$kind" --only "$grp" --inventory "$INV" ${FETCH_ARGS:-} || exit 1
      done ) &
    pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
if [ $rc -eq 0 ]; then date > "$OUT/$MARK.DONE"; else date > "$OUT/$MARK.FAILED"; fi
