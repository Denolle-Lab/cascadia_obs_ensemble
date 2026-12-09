#!/usr/bin/env bash
# P2 (track P, plan EL-110) after the VP1 verifiers (A: EL-113, B: EL-114). Replaces the rf and table steps of
# run_p2.sh (one arm, largest-|peak| picker) with p15_rf_arms.py (positive peaks, two arms, two bands, water-echo
# rule), and adds a calibration fetch with a relaxed event selection at the stage-1 OBS only. Resumable (H/V days
# and window files that exist are skipped; the cheap select/arms/table steps rerun). PRIVATE outputs only.
#   a:     stage-2 H/V (3 workers, resumes)  ||  calibration fetch (1 reader; stage-1 OBS; M >= 1, S-P >= 4 s, top
#          NMAX, events not already fetched -> rf/<STA>/win_local_r.npz) followed by the calibration (p15 on
#          win_local.npz + win_local_r.npz, all events of both selections; p06 --arms; p13) -> $OUT/calib/;
#          then the stage-2 H/V pick.
#   b:     select (M >= 2, S-P >= 7 s, top NMAX: the stage-1 rule, same for every OBS) over union.csv, then fetch
#          with $READERS readers.
#   final: p15 over union.csv (win_local.npz only), p06 --arms, p14 summary, p08 counts -> $OUT/final/.
# Readers: step a uses 3 (H/V) + 1 (fetch); step b uses $READERS (default 4); never more than 4.
# Markers: $OUT/p2b_{a,calib,b,final}.{DONE,FAILED}.
# Usage: setsid nohup bash run_p2b.sh <out_dir> <a|b|final|all> > log 2>&1 < /dev/null &
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$1"; WHICH="$2"
NMAX="${NMAX:-300}"; READERS="${READERS:-4}"; CALIB_LABEL="${CALIB_LABEL:-uncalibrated}"
ENV=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default
PY="nice -n 15 $ENV/bin/python"
export LD_LIBRARY_PATH="$ENV/lib" PYTHONPATH=/wd1/mdenolle_data/pyext
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export INV="$OUT/inventory_obs.xml" KINDS=local
WATER="$OUT/water_inventory.csv"
step() { echo "== $(date '+%H:%M:%S') $1"; }
mark() { rm -f "$OUT/p2b_$1.DONE" "$OUT/p2b_$1.FAILED"; }
ok()   { date > "$OUT/p2b_$1.DONE"; }
bad()  { echo "FAILED $1 at: $2"; date > "$OUT/p2b_$1.FAILED"; }

calib() {
    mark calib
    local s1="$OUT/stage1.csv" d="$OUT/calib"
    mkdir -p "$d"
    step "calib fetch (relaxed selection, 1 reader)"
    MARK=fetch_calib FETCH_ARGS="--sel-name events_local_r.csv --exclude-npz win_local.npz --win-name win_local_r.npz" \
        bash "$HERE/run_fetch.sh" "$s1" "$OUT" 1 > "$d/fetch_calib.log" 2>&1
    [ -e "$OUT/fetch_calib.DONE" ] || { bad calib fetch; return 1; }
    step "calib arms"
    $PY "$HERE/p15_rf_arms.py" --stations-csv "$s1" --out "$OUT" --dest "$d/psp_arms_calib.csv" \
        --win-files win_local.npz,win_local_r.npz --water-csv "$WATER" > "$d/psp_arms_calib.log" 2>&1 \
        || { bad calib arms; return 1; }
    step "calib table"
    $PY "$HERE/p06_table.py" --out "$OUT" --stations-csv "$s1" --arms "$d/psp_arms_calib.csv" \
        --dest "$d/table_calib.csv" > "$d/table_calib.log" 2>&1 || { bad calib table; return 1; }
    $PY "$HERE/p13_calibration.py" --table "$d/table_calib.csv" --dest "$d/calibration.csv" \
        > "$d/calibration.log" 2>&1 || { bad calib p13; return 1; }
    step "calib done"; ok calib
}

stage_a() {
    mark a
    step "a: stage-2 H/V (3 workers) || calibration (1 reader)"
    $PY "$HERE/p01_hv.py" run --stations-csv "$OUT/stage2.csv" --out "$OUT" --days 8 --days-nv 12 --workers 3 \
        --inventory "$INV" &
    local hv=$!
    calib &
    local cb=$!
    local rc=0
    wait "$hv" || { bad a hv; rc=1; }
    wait "$cb" || rc=1
    [ $rc -eq 0 ] || { [ -e "$OUT/p2b_a.FAILED" ] || bad a calib; return 1; }
    step "a: stage-2 H/V pick"
    $PY "$HERE/p01_hv.py" pick --stations-csv "$OUT/stage2.csv" --out "$OUT" || { bad a hv_pick; return 1; }
    step "a done"; ok a
}

stage_b() {
    mark b
    local u="$OUT/union.csv"
    step "b: select over union"
    $PY "$HERE/p03_psp.py" select --stations-csv "$u" --out "$OUT" --nmax "$NMAX" > "$OUT/final_select.log" 2>&1 \
        || { bad b select; return 1; }
    step "b: fetch ($READERS readers)"
    MARK=fetch bash "$HERE/run_fetch.sh" "$u" "$OUT" "$READERS"
    [ -e "$OUT/fetch.DONE" ] || { bad b fetch; return 1; }
    step "b done"; ok b
}

final() {
    mark final
    local u="$OUT/union.csv" d="$OUT/final"
    mkdir -p "$d"
    step "final arms"
    $PY "$HERE/p15_rf_arms.py" --stations-csv "$u" --out "$OUT" --dest "$d/psp_arms.csv" --win-files win_local.npz \
        --water-csv "$WATER" > "$d/psp_arms.log" 2>&1 || { bad final arms; return 1; }
    step "final table (label: $CALIB_LABEL)"
    $PY "$HERE/p06_table.py" --out "$OUT" --stations-csv "$u" --arms "$d/psp_arms.csv" --calib-label "$CALIB_LABEL" \
        --dest "$d/sediment_delays_p2.csv" > "$d/table.log" 2>&1 || { bad final table; return 1; }
    $PY "$HERE/p14_p2_summary.py" --table "$d/sediment_delays_p2.csv" --stations "$OUT/p00_stations.csv" \
        --dest-table "$d/sediment_delays_p2_summary.csv" --dest-json "$d/p2_summary.json" > "$d/summary.log" 2>&1 \
        || { bad final summary; return 1; }
    cp "$OUT/rf_select_summary.csv" "$d/" 2>/dev/null
    $PY "$HERE/p08_counts.py" --out "$OUT" --arms "$d/psp_arms.csv" --psp-tags none --dest "$d/stage_counts.csv" > "$d/counts.log" 2>&1 \
        || { bad final counts; return 1; }
    step "final done"; ok final
}

case "$WHICH" in
    a) stage_a ;;
    calib) calib ;;
    b) stage_b ;;
    final) final ;;
    all) stage_a && stage_b && final ;;
    *) echo "usage: run_p2b.sh <out_dir> <a|calib|b|final|all>"; exit 2 ;;
esac
