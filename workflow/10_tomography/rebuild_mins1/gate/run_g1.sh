#!/bin/bash
# run_g1.sh LABEL NC [g1_runner options...]: detached G1 run with markers gate/markers/<LABEL>.{RUNNING,DONE,FAILED}
# exit codes of g1_runner.py: 0 PASS, 2 EXPLAIN, 3 STOP (all = a finished gate), 1 or other = error
G=/wd1/mdenolle_data/paper_plan/cascade_driven/rebuild_mins1/gate
L=$1; shift
mkdir -p $G/markers $G/logs
echo "$$ $(date '+%F %T')" > $G/markers/$L.RUNNING
export LD_LIBRARY_PATH=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/lib PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
cd $G && nice -n 10 /home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/bin/python $G/g1_runner.py "$@" --label $L > $G/logs/$L.log 2>&1
rc=$?
rm -f $G/markers/$L.RUNNING
case $rc in 0|2|3) echo "exit $rc $(date '+%F %T')" > $G/markers/$L.DONE ;; *) echo "exit $rc $(date '+%F %T')" > $G/markers/$L.FAILED ;; esac
