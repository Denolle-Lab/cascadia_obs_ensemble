#!/bin/bash
# N1a chain A (PRIVATE outputs in /wd4/mdenolle_depthfix/N): static terms Nootka -> decomposition (it0 and converged
# static terms) -> static terms Blanco. Each step resumes (finished run folders are skipped). 8 processes (chain B runs
# the SSST arm with the other 8; D-B174 limit 16 for track N).
set -u
N=/wd4/mdenolle_depthfix/N
cd "$(dirname "$0")"
export N1A_NPROC=${N1A_NPROC:-8}
bash run_detached.sh static_nootka static nootka || exit 1
[ -e $N/markers/static_nootka.DONE ] || exit 1
K=$(python3 -c "import json;print(json.load(open('$N/static/nootka/static.json'))['iterations'])")
bash run_detached.sh decomp decomp --terms $N/static/nootka/terms_it$K.in
bash run_detached.sh static_blanco static blanco
