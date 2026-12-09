#!/bin/bash
# N1a chain B (PRIVATE outputs in /wd4/mdenolle_depthfix/N): SSST arm (production Loc2ssst recipe + zero-mean + damping,
# to convergence) on Nootka, then Blanco; 8 processes. Resume: rerun (history.json and finished passes are kept).
set -u
cd "$(dirname "$0")"
export N1A_NPROC=${N1A_NPROC:-8} SCRIPT=n1a_ssst.py
bash run_detached.sh ssst_nootka nootka --maxpass 10
bash run_detached.sh ssst_blanco blanco --maxpass 10
