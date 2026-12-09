#!/bin/bash
# N1a chain E (PRIVATE outputs in /wd4/mdenolle_depthfix/N): after the jackknife (chain C) is done, rerun the static
# Nootka iterations 4 (production number of updates) and 15 (last) with the scatter files kept (n1a_run.py scat), 4
# processes, for the two-mode PDF count (coordinator 23:11; n1a_bimodal.py). Then it manages the live SSST process cap
# (ssst_r6/control/nproc, nproc_lss, read by chains B and D at each launch) inside the track-N cap of 12:
# 6 while both SSST chains run, 12 when only one is left. Stop it (kill its process group) to stop the cap changes.
set -u
N=/wd4/mdenolle_depthfix/N
C=$N/ssst_r6/control
cd "$(dirname "$0")"
export N1A_NPROC=4
until [ -e $N/markers/jack.DONE ] || [ -e $N/markers/jack.FAILED ]; do sleep 60; done
bash run_detached.sh scat_nootka_it4 scat nootka 4
bash run_detached.sh scat_nootka_it15 scat nootka 15
echo 6 > $C/nproc; echo 6 > $C/nproc_lss; echo "$(date '+%F %T %Z') cap 6 (chains B and D)" >> $N/logs/cap_changes.log
until [ -e $N/markers/ssst_blanco.DONE ] || [ -e $N/markers/ssst_blanco.FAILED ] || \
      [ -e $N/markers/ssst_nootka_obsS4.DONE ] || [ -e $N/markers/ssst_nootka_obsS4.FAILED ]; do sleep 60; done
echo 12 > $C/nproc; echo 12 > $C/nproc_lss; echo "$(date '+%F %T %Z') cap 12 (one SSST chain left)" >> $N/logs/cap_changes.log
