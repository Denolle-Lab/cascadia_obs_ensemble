#!/bin/bash
D=/wd1/mdenolle_data/paper_plan/v4b_reloc_1219/production; L=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default; cd $D/code; P="env LD_LIBRARY_PATH=$L/lib $L/bin/python"; date
$P p1_prepare.py > $D/p1.log 2>&1 || { echo P1 FAILED; tail -15 $D/p1.log; exit 1; }; cat $D/p1.log; date
$P p2_locate.py > $D/p2.log 2>&1 || { echo P2 FAILED; tail -15 $D/p2.log; exit 1; }; cat $D/p2.log; date
