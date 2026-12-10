#!/bin/bash
# Q9A step 2 stage a, V2 positive control (DRAFT/TEST RUN, region config not signed off; PRIVATE rows).
# Runs VF2b-C's own vfc_real.py, unchanged, at OZB.CN with --picked-only, split by event over 4 processes.
# Usage: q9a2_pc.sh SCR VFC_CODE     (SCR: the config's scr; VFC_CODE: the config's vfc_code)
# Needs SCR/py.sh (pixi python, nice 15, 1 BLAS thread) and SCR/work/pc_events_PRIVATE.txt (4 comma lists of pids).
set -u
SCR=$1; VFC=$2
mkdir -p "$SCR/work/pc" "$SCR/logs"
i=0
while read -r ev; do
  i=$((i+1))
  ( /usr/bin/time -f "%U %S %e %M" -o "$SCR/logs/pc_part$i.time" \
      "$SCR/py.sh" "$VFC/vfc_real.py" --sta OZB.CN --out "$SCR/work/pc/part$i" --picked-only --events "$ev" \
      > "$SCR/logs/pc_part${i}_PRIVATE.log" 2>&1 ) &
done < "$SCR/work/pc_events_PRIVATE.txt"
wait
echo "pc done $(date -Iseconds)"
