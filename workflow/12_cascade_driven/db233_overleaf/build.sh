#!/bin/bash
# page -> LaTeX -> PDF check. Usage: build.sh PAGE BIB DOIMAP OUT
L=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs; H=$(cd "$(dirname "$0")"; pwd)
env LD_LIBRARY_PATH=$L/default/lib $L/default/bin/python $H/html2tex.py "$1" "$2" "$3" /wd1/mdenolle_data/paper_plan/paper_draft_1218/figs "$4" || exit 1
mkdir -p "$4/../pdf"
for f in main supplement; do env LD_LIBRARY_PATH=$L/paper/lib $L/paper/bin/tectonic -X compile --keep-logs -o "$4/../pdf" "$4/$f.tex" > "$4/../pdf/$f.console.txt" 2>&1 & p="$p $!"; done
rc=0; for q in $p; do wait $q || rc=1; done
exit $rc
