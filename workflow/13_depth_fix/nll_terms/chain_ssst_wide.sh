#!/bin/bash
# N1a chain D (PRIVATE outputs in /wd4/mdenolle_depthfix/N): SSST arm with the S residual cap widened to 4 s for OBS
# (land S stays 2 s, P 1 s; n1a_ssst.py --obs-s-max 4), Nootka only (Blanco has 62 margin-OBS S picks). Asked by the
# coordinator 22:47 after verifier B. Starts when chain C (jackknife, which follows chain A) or chain B (SSST Blanco) has
# finished, so that track N stays within its process cap (14 from 22:47: B or C plus D = 6 + 6 or 8 + 6); the production
# pools read the cap live from ssst_r6/control/nproc (6), shared with chain B.
# CPU time of the whole step (children included) goes to logs/ssst_nootka_obsS4.time. Resume: rerun.
set -u
N=/wd4/mdenolle_depthfix/N
cd "$(dirname "$0")"
export N1A_NPROC=${N1A_NPROC:-6} SCRIPT=n1a_ssst.py
until [ -e $N/markers/ssst_blanco.DONE ] || [ -e $N/markers/ssst_blanco.FAILED ] || [ -e $N/markers/jack.DONE ] || \
      [ -e $N/markers/jack.FAILED ]; do sleep 60; done
/usr/bin/time -f "cpu_user_s %U cpu_sys_s %S wall_s %e" -o $N/logs/ssst_nootka_obsS4.time \
    bash run_detached.sh ssst_nootka_obsS4 nootka --maxpass 10 --obs-s-max 4
