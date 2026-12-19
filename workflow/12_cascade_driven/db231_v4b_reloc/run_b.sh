#!/bin/bash
# Part B: four models at once (24 NonLinLoc jobs each) and the forward check; then the scores. Stops at the first failure.
O=/wd1/mdenolle_data/paper_plan/v4b_reloc_1219; L=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default; cd $O/code; P="env LD_LIBRARY_PATH=$L/lib NP=24 $L/bin/python"; date
$P r4_nll.py run "v0.5.3-B" > $O/r4_v053B.log 2>&1 & 
$P r4_nll.py run "v0.4.2" > $O/r4_v042.log 2>&1 & 
$P r4_nll.py run "v0.5.2" > $O/r4_v052.log 2>&1 & 
$P r4_nll.py run "network 1D" > $O/r4_1d.log 2>&1 & 
$P r6_forward.py > $O/r6.log 2>&1 & 
for i in 1 2 3 4 5; do wait -n; c=$?; if [ $c -ne 0 ]; then echo "A JOB FAILED ($c)"; tail -n 6 $O/r4_*.log $O/r6.log | cut -c1-400; kill $(jobs -p) 2>/dev/null; exit 1; fi; echo "job done $(date +%T)"; done
$P r5_score.py > $O/r5.log 2>&1 || { echo "SCORES FAILED"; tail -20 $O/r5.log; exit 1; }
date; echo ALL_OK; tail -n 4 $O/r4_v*.log $O/r4_1d.log; cat $O/r6.log; cat $O/r5.log
