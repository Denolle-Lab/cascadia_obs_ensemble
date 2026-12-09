#!/usr/bin/env bash
# P1 (track P): the whole pilot chain for a station list, resumable (H/V days, event windows and coherence days that
# exist are skipped; the cheap table steps rerun). Markers: $OUT/pilot.{DONE,FAILED}. PRIVATE outputs only.
# Usage: setsid nohup bash run_pilot.sh <out_dir> <STA.NET,...> <late_s STA.NET,...> > log 2>&1 < /dev/null &
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$1"; STAS="$2"; LATE="${3:-}"
ENV=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default
PY="nice -n 15 $ENV/bin/python"
export LD_LIBRARY_PATH="$ENV/lib" PYTHONPATH=/wd1/mdenolle_data/pyext
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
rm -f "$OUT/pilot.DONE" "$OUT/pilot.FAILED"
fail() { echo "FAILED at: $1"; date > "$OUT/pilot.FAILED"; exit 1; }
step() { echo "== $(date '+%H:%M:%S') $1"; }
CSV="$OUT/p00_stations.csv"
step p00;       $PY "$HERE/p00_stations.py" --out "$OUT" --stations "$STAS" || fail p00
step inventory; $PY "$HERE/sed_common.py" subset-inv "$CSV" "$OUT/inventory_pilot.xml" || fail inventory
step avail;     $PY "$HERE/p01_hv.py" avail --stations-csv "$CSV" --out "$OUT" --inventory "$OUT/inventory_pilot.xml" || fail avail
step hv;        $PY "$HERE/p01_hv.py" run --stations-csv "$CSV" --out "$OUT" --days-nv 12 --workers 3 \
                    --inventory "$OUT/inventory_pilot.xml" || fail hv
step hv_pick;   $PY "$HERE/p01_hv.py" pick --stations-csv "$CSV" --out "$OUT" || fail hv_pick
step local;     $PY "$HERE/p02_events.py" local --stations-csv "$CSV" --out "$OUT" || fail p02_local
step tele;      $PY "$HERE/p02_events.py" tele --stations-csv "$CSV" --out "$OUT" || fail p02_tele
step select;    $PY "$HERE/p03_psp.py" select --stations-csv "$CSV" --out "$OUT" || fail select
step fetch;     bash "$HERE/run_fetch.sh" "$CSV" "$OUT" 3; [ -e "$OUT/fetch.DONE" ] || fail fetch
step coherence; $PY "$HERE/p09_coherence.py" --stations-csv "$CSV" --out "$OUT" || fail coherence
if [ -n "$LATE" ]; then
    step late_s; $PY "$HERE/p05_late_s.py" --stations-csv "$CSV" --out "$OUT" --stations "$LATE" \
                     --fig "$OUT/late_s/fig_late_s.png" --inventory "$OUT/inventory_pilot.xml" || fail late_s
    $PY "$HERE/p10_resid_distance.py" --out "$OUT" || fail p10
fi
step rf
for t in "local lo 0.5,5 4" "local mid 1,8 6" "local hi 2,10 10" "tele bb 0.05,2 2" "tele hf 0.3,3 3"; do
    set -- $t
    $PY "$HERE/p03_psp.py" rf --stations-csv "$CSV" --out "$OUT" --kind "$1" --band "$3" --gauss "$4" --tag "$2" \
        > "$OUT/rf_$1_$2.log" 2>&1 || fail "rf $1 $2"
done
step done; date > "$OUT/pilot.DONE"
