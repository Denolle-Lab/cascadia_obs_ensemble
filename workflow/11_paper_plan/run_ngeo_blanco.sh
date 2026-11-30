#!/bin/bash
# Blanco bends gate (D-B118, test 2): every step in order. Rules: data/paper_plan/ngeo_gates/blanco_bends/RULES.md.
# Steps: prereg (label-free geometry and inventory), power (label-free), synthetic (code test), real, verify
# (post-hoc verification-stage analyses, RULES 17 item 8), report.
# Output: /wd1/mdenolle_data/paper_plan/ngeo_gates/blanco_bends/ (report.html, tables/, figures/) and the small tables
# in data/paper_plan/ngeo_gates/blanco_bends/. nice 10, one process at a time, waits while MemAvailable < 150 GB.
# Usage (from the repository root): bash workflow/11_paper_plan/run_ngeo_blanco.sh [steps]
set -euo pipefail
M=/home/mdenolle/cascadia_obs_ensemble
export LD_LIBRARY_PATH=$M/.pixi/envs/default/lib OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY="nice -n 10 $M/.pixi/envs/default/bin/python"
STEPS=${1:-"real verify report"}
cd "$(dirname "$0")"
for s in $STEPS; do
    echo "== $s $(date)"
    while [ "$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)" -lt 150 ]; do sleep 60; done
    case $s in
        prereg)    $PY ngeo_blanco_prereg_geom.py; $PY ngeo_blanco_prereg_final.py ;;
        power)     $PY ngeo_blanco_power.py ;;
        synthetic) $PY ngeo_blanco_test.py --synthetic ;;
        real)      $PY ngeo_blanco_test.py --real ;;
        verify)    $PY ngeo_blanco_verify.py ;;
        report)    $PY ngeo_blanco_report.py ;;
        *) echo "unknown step $s"; exit 1 ;;
    esac
done
