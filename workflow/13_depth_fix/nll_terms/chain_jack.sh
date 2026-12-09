#!/bin/bash
# N1a chain C (PRIVATE outputs in /wd4/mdenolle_depthfix/N): nearest-station jackknife (it0 and converged static terms,
# both sets). Waits until chain A has finished (static_blanco DONE) so that track N stays at <= 16 processes (D-B174),
# then runs with 8 processes. Resume: rerun (finished run folders are skipped).
set -u
N=/wd4/mdenolle_depthfix/N
cd "$(dirname "$0")"
export N1A_NPROC=${N1A_NPROC:-8}
until [ -e $N/markers/static_blanco.DONE ] || [ -e $N/markers/static_blanco.FAILED ]; do sleep 60; done
[ -e $N/markers/static_blanco.DONE ] || exit 1
KN=$(python3 -c "import json;print(json.load(open('$N/static/nootka/static.json'))['iterations'])")
KB=$(python3 -c "import json;print(json.load(open('$N/static/blanco/static.json'))['iterations'])")
bash run_detached.sh jack jack --terms-nootka $N/static/nootka/terms_it$KN.in --terms-blanco $N/static/blanco/terms_it$KB.in
