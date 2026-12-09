#!/bin/bash
# N1a detached launcher (PRIVATE outputs in /wd4/mdenolle_depthfix/N): bash run_detached.sh <name> <n1a_run.py args...>
# Markers /wd4/mdenolle_depthfix/N/markers/<name>.{RUNNING,DONE,FAILED}; log /wd4/mdenolle_depthfix/N/logs/<name>.log.
# Resume: rerun the same command; finished run folders (run.json) are skipped.
# SCRIPT (env) selects the python script (default n1a_run.py; the SSST arm uses n1a_ssst.py).
set -u
N=/wd4/mdenolle_depthfix/N; name=$1; shift
mkdir -p $N/markers $N/logs
export LD_LIBRARY_PATH=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/lib PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$(dirname "$0")"
rm -f $N/markers/$name.DONE $N/markers/$name.FAILED
echo "$$ $(date '+%F %T %Z')" > $N/markers/$name.RUNNING
nice -n 15 /home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/bin/python ${SCRIPT:-n1a_run.py} "$@" >> $N/logs/$name.log 2>&1
rc=$?
rm -f $N/markers/$name.RUNNING
if [ $rc = 0 ]; then date '+%F %T %Z' > $N/markers/$name.DONE; else echo "rc $rc $(date '+%F %T %Z')" > $N/markers/$name.FAILED; fi
