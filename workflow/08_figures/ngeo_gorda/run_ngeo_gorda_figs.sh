#!/bin/bash
# Nature Geoscience figure set, storyline Gorda (D-B118): every figure, the font check and the review page.
# Usage (from any checkout): bash workflow/08_figures/ngeo_gorda/run_ngeo_gorda_figs.sh [names, default all]
#   names: palette fig1 fig2 fig3 fig4 fig5 ed1 ed2 ed3 ed4 ed5 ed6 ed7 ed8 fonts review
#   coded build (gate run labels, verdict banner) for the coordinator: NGEO_CODED=1 bash ... fig3 ed3
# Gate tables are read only (ngeo_gorda.yaml gate_tables / gate_big); outputs go to `out` of the configuration.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
M=/home/mdenolle/cascadia_obs_ensemble
export LD_LIBRARY_PATH=$M/.pixi/envs/default/lib OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 NGEO_CODED=${NGEO_CODED:-}
cd "$HERE/../../.."
nice -n 10 $M/.pixi/envs/default/bin/python workflow/08_figures/ngeo_gorda/ngeo_gorda_figs.py \
    --config "${NGEO_GORDA_CFG:-$HERE/ngeo_gorda.yaml}" ${@:-all}
