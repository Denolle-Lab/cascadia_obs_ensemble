#!/bin/bash
# Blanco figure set in Nature Geoscience format (Methods and Extended Data package plus one main-text candidate):
# every figure, the manifest and the review page.
# Usage (from any checkout): bash workflow/08_figures/ngeo_blanco/run_ngeo_blanco_figs.sh [config.yaml] [names, default all]
# The test panels read the outputs of the Blanco bends gate (D-B118 test 2; ngeo_blanco_test.py --real) from the paths in
# the config (gate_outputs); rerun this script after the gate verdict is committed. nice 10, 2 threads, waits while
# MemAvailable < 150 GB.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
M=/home/mdenolle/cascadia_obs_ensemble
CFG=${1:-$HERE/ngeo_blanco.yaml}
shift || true
export LD_LIBRARY_PATH=$M/.pixi/envs/default/lib OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
while [ "$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)" -lt 150 ]; do sleep 60; done
cd "$HERE/../../.."
nice -n 10 $M/.pixi/envs/default/bin/python workflow/08_figures/ngeo_blanco/make_figs.py --config "$CFG" ${@:-all}
