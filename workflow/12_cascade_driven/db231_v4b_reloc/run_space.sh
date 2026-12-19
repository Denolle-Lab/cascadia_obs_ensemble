#!/bin/bash
O=/wd1/mdenolle_data/paper_plan/v4b_reloc_1219; L=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default; cd $O/code; P="env LD_LIBRARY_PATH=$L/lib NP=26 $L/bin/python"
i=0; for m in "v0.4.2" "v0.5.2" "v0.5.3-B" "network 1D"; do i=$((i+1)); $P r7_space.py "$m" > $O/r7_$i.log 2>&1 & done
for k in 1 2 3 4; do wait -n; c=$?; [ $c -ne 0 ] && { echo "FAILED"; tail -n 12 $O/r7_*.log | cut -c1-300; kill $(jobs -p) 2>/dev/null; exit 1; }; done
cp $O/partB_scores.csv $O/partB_scores_before_space.csv
$P r5_score.py > $O/r5_space.log 2>&1 || { tail $O/r5_space.log; exit 1; }
cat $O/r7_1.log; for k in 2 3 4; do grep space $O/r7_$k.log; done
env LD_LIBRARY_PATH=$L/lib $L/bin/python -c "
import pandas as pd; pd.set_option('display.width',220,'display.max_columns',30); a=pd.read_csv('$O/partB_scores_before_space.csv'); s=pd.read_csv('$O/partB_scores.csv'); b=a.merge(s,on=['reg','model','arm'],suffixes=('','_n')); print('old arms unchanged:',bool((abs(b.d-b.d_n)<1e-9).all()),len(b),len(a))
print(s[s.arm=='space'][['reg','model','n','d','d_lo','d_hi','d_v4B','gain','gain_lo','gain_hi','dz','dz_lo','dz_hi','dz_v4B','spread','spread_v4B','rho','rho_lo','rho_hi','rho_v4B','works']].round(2).to_string(index=False))"
