#!/bin/bash
# D-B119 study (3) Alvin Canyon scoping: full rebuild. Downloads (alvin_fetch.sh) are run once, separately.
set -euo pipefail
export LD_LIBRARY_PATH=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/lib
PY="/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/bin/python -I"
cd "$(dirname "$0")"
$PY alvin_geometry.py     # freeze external geometry (no events read)
$PY alvin_inventory.py    # counts, coverage, quality, independent catalogs (no discriminating statistic)
$PY alvin_power.py        # synthetic power from counts
$PY alvin_figures.py      # map + coverage figures
$PY alvin_report.py       # scoping.html
