#!/usr/bin/env bash
# P2 (track P, plan EL-110): sediment delays from local Ps-P at every OBS, in three stages, resumable (H/V days and
# event windows that exist are skipped; the cheap select/rf/table steps rerun). PRIVATE outputs only.
#   1: calibration OBS (stage1.csv: within 10 km of a Zhu 2020 site): H/V (check), local Ps-P 1-8 and 2-10 Hz,
#      station table and calibration table -> $OUT/stage1/
#   2: oceanic OBS (stage2.csv): H/V (check), local Ps-P 1-8 and 2-10 Hz -> $OUT/stage2/
#   3: forearc OBS (stage3.csv): local Ps-P 2-10 Hz only (whole-column delay) -> $OUT/stage3/
#   final: 2-10 Hz stacks over stage 2 + 3, select summary over all, station table and counts -> $OUT/final/
# No teleseismic windows (KINDS=local). Readers: H/V 3 workers, fetch $READERS station groups, never together.
# Markers: $OUT/stage{1,2,3,final}.{DONE,FAILED}.
# Usage: setsid nohup bash run_p2.sh <out_dir> <1|2|3|final|all> > log 2>&1 < /dev/null &
# (p00_stations.py, availability/, inventory_obs.xml, p12_p2_sets.py and p02_events.py local are run once before.)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$1"; WHICH="$2"
NMAX="${NMAX:-300}"; READERS="${READERS:-4}"
ENV=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default
PY="nice -n 15 $ENV/bin/python"
export LD_LIBRARY_PATH="$ENV/lib" PYTHONPATH=/wd1/mdenolle_data/pyext
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export INV="$OUT/inventory_obs.xml" KINDS=local
step() { echo "== $(date '+%H:%M:%S') $1"; }

rf() {  # rf <csv> <tag> <band> <gauss>
    $PY "$HERE/p03_psp.py" rf --stations-csv "$1" --out "$OUT" --kind local --band "$3" --gauss "$4" --tag "$2" \
        > "$OUT/rf_local_$2.log" 2>&1
}
snap() {  # snap <dir> <files...>: copy the stage's tables (later stages overwrite the shared files)
    local d="$1"; shift; mkdir -p "$d"
    for f in "$@"; do [ -e "$OUT/$f" ] && cp "$OUT/$f" "$d/"; done
}

stage() {
    local n="$1" csv="$OUT/stage$1.csv"
    rm -f "$OUT/stage$n.DONE" "$OUT/stage$n.FAILED"
    fail() { echo "FAILED stage $n at: $1"; date > "$OUT/stage$n.FAILED"; return 1; }
    if [ "$n" != 3 ]; then
        step "s$n hv";      $PY "$HERE/p01_hv.py" run --stations-csv "$csv" --out "$OUT" --days 8 --days-nv 12 \
                                --workers 3 --inventory "$INV" || { fail hv; return 1; }
        step "s$n hv_pick"; $PY "$HERE/p01_hv.py" pick --stations-csv "$csv" --out "$OUT" || { fail hv_pick; return 1; }
    fi
    step "s$n select";  $PY "$HERE/p03_psp.py" select --stations-csv "$csv" --out "$OUT" --nmax "$NMAX" \
                            || { fail select; return 1; }
    snap "$OUT/stage$n" rf_select_summary.csv
    step "s$n fetch";   bash "$HERE/run_fetch.sh" "$csv" "$OUT" "$READERS"; [ -e "$OUT/fetch.DONE" ] || { fail fetch; return 1; }
    step "s$n rf"
    if [ "$n" != 3 ]; then rf "$csv" local_mid 1,8 6 || { fail "rf mid"; return 1; }; fi
    rf "$csv" local_hi 2,10 10 || { fail "rf hi"; return 1; }
    snap "$OUT/stage$n" psp_local_mid.csv psp_local_hi.csv hv_stations.csv hv_days.csv hv_run_log.csv
    if [ "$n" = 1 ]; then
        step "s1 table"
        $PY "$HERE/p06_table.py" --out "$OUT" --stations-csv "$csv" --psp-tags local_mid,local_hi \
            --dest "$OUT/stage1/table_stage1.csv" > "$OUT/stage1/table_stage1.log" 2>&1 || { fail table; return 1; }
        $PY "$HERE/p13_calibration.py" --table "$OUT/stage1/table_stage1.csv" \
            --dest "$OUT/stage1/calibration_stage1.csv" || { fail calibration; return 1; }
        for t in local_mid local_hi; do
            $PY "$HERE/p04_fig_rf.py" --stations-csv "$csv" --out "$OUT" --tag "$t" \
                --fig "$OUT/stage1/fig_rf_stage1_$t.png" > /dev/null 2>&1 || echo "figure $t failed (not blocking)"
        done
    fi
    step "s$n done"; date > "$OUT/stage$n.DONE"
}

final() {
    rm -f "$OUT/stagefinal.DONE" "$OUT/stagefinal.FAILED"
    fail() { echo "FAILED final at: $1"; date > "$OUT/stagefinal.FAILED"; return 1; }
    local u="$OUT/union.csv"
    step "final select"; $PY "$HERE/p03_psp.py" select --stations-csv "$u" --out "$OUT" --nmax "$NMAX" \
                             > "$OUT/final_select.log" 2>&1 || { fail select; return 1; }
    step "final rf hi";  rf "$u" local_hi 2,10 10 || { fail "rf hi"; return 1; }
    step "final rf mid"; rf "$OUT/stage2.csv" local_mid 1,8 6 || { fail "rf mid"; return 1; }
    step "final hv_pick"; $PY "$HERE/p01_hv.py" pick --stations-csv "$OUT/stage2.csv" --out "$OUT" \
                              || { fail hv_pick; return 1; }
    snap "$OUT/final" psp_local_mid.csv psp_local_hi.csv hv_stations.csv hv_days.csv hv_run_log.csv \
        rf_select_summary.csv events_local_counts.json
    step "final done"; date > "$OUT/stagefinal.DONE"
}

case "$WHICH" in
    1|2|3) stage "$WHICH" ;;
    final) final ;;
    all)   stage 1 && stage 2 && stage 3 && final ;;
    *) echo "usage: run_p2.sh <out_dir> <1|2|3|final|all>"; exit 2 ;;
esac
