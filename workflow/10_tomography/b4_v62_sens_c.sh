#!/bin/bash
# D-B157 arm C (network 1D models), copy of b4_v62_sens.sh (kept separate: that script was being executed by arms A and B
# when this was written, and bash reads a script as it runs). Differences: the arm's own station list, wide list and obs
# tiles when $AR/stations.txt, $AR/wide.txt, $AR/obs exist (the tiles of the events in the model's node region), and
# the product is v0.4.3<ARM> carrying attrs network_1d (b4_time_grids.network_1d).
# Catalog v6.2 step 3 (proposed D-B137): one arm of the sensitivity test (b4_v62_sens.py docstring).
#   ARM v042: the v6.1 grids (model v0.4.2), relocation only (run 2026-12-05 12:17 with the v6.1 recipe: Loc2ssst grids)
#   ARM v042s: the same with the D-B128 path-scaled SSST corrections (b4_v6_reloc.lss_path_scale, V6_LSS_SCALE=1)
#   ARM nom|m78|m82|c5|c7: product v0.4.3<ARM> (b4_v62_model.py build, store /wd4/mdenolle_v62/sens/models), its fine
#     grids for the stations of stations.txt, its wide grids for the STA:PH of wide.txt, then the relocation
# Relocation = production code b4_v6_reloc.py on the sampled obs tiles: plan, it0, Loc2ssst 9999 (static), it1,
# Loc2ssst 16 km, it2 (D-B103 without coherence). Resumable: every stage skips what is done.
# Processes: control files $SENS/control/nproc_grid_<ARM> (grid jobs) and $SENS/arms/<ARM>/control/nproc{,_lss}.
#   setsid nohup nice -n 10 bash workflow/10_tomography/b4_v62_sens.sh nom > /wd4/mdenolle_v62/sens/logs/nom.log 2>&1 &
set -u
ARM=$1
CODE=/home/mdenolle/wt_v62
W=$CODE/workflow/10_tomography
SENS=/wd4/mdenolle_v62/sens
ENV=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default
MENV=/home/mdenolle/wt_tomo_res/.pixi/envs/models
PY="env LD_LIBRARY_PATH=$ENV/lib $ENV/bin/python"
MPY="env LD_LIBRARY_PATH=$MENV/lib MODEL_STORE=$SENS/models $MENV/bin/python"
TIME=time_sens
GR=$SENS/grids/$ARM
AR=$SENS/arms/$ARM
V61=/wd1/mdenolle_data/reloc_v61/run
log() { echo "$(date '+%F %T') [$ARM] $*"; }
STL=$SENS/stations.txt; [ -e $AR/stations.txt ] && STL=$AR/stations.txt
WDL=$SENS/wide.txt; [ -e $AR/wide.txt ] && WDL=$AR/wide.txt
OBSD=$SENS/obs; [ -d $AR/obs ] && OBSD=$AR/obs
mkdir -p $SENS/control $SENS/logs $AR/control
[ -e $SENS/control/nproc_grid_$ARM ] || echo 12 > $SENS/control/nproc_grid_$ARM
[ -e $AR/control/nproc ] || echo 12 > $AR/control/nproc
[ -e $AR/control/nproc_lss ] || echo 8 > $AR/control/nproc_lss

complete() {   # every station-phase of the list has a complete grid in folder $1 (list items STA or STA:PH)
  $PY - "$1" "$2" <<'EOF'
import sys
from pathlib import Path
d, items = Path(sys.argv[1]), Path(sys.argv[2]).read_text().strip().split(",")
want = [(i.split(":")[1], i.split(":")[0]) if ":" in i else (ph, i) for i in items for ph in (("P", "S") if ":" not in i else ("",))]
bad = []
for ph, sta in want:
    h, b = d / f"cascadia3d.{ph}.{sta}.time.hdr", d / f"cascadia3d.{ph}.{sta}.time.buf"
    n = [int(v) for v in h.read_text().split()[:3]] if h.exists() else None
    if not (n and b.exists() and b.stat().st_size == 4 * n[0] * n[1] * n[2]):
        bad.append(f"{ph}.{sta}")
print(f"{d}: {len(want) - len(bad)}/{len(want)} complete")
sys.exit(1 if bad else 0)
EOF
}

if [ "$ARM" = v042 ] || [ "$ARM" = v042s ]; then
  FINE=$V61/time_v6_v0.4.2; WIDE=$V61/wide_time_v6_v0.4.2; GMD5=$V61/grids_time_v6_v0.4.2.md5
else
  FINE=$GR/$TIME; WIDE=$GR/wide_$TIME; GMD5=$GR/grids_$TIME.md5
  mkdir -p $GR
  if [ ! -e $GR/fine.done ]; then
    log "fine grids of v0.4.3$ARM ($(tr ',' '\n' < $STL | wc -l) stations)"
    (cd $CODE && $MPY $W/b4_time_grids.py 0.4.3$ARM $TIME --stations "$(tr -d '\n' < $STL)" --root $GR \
       --nproc 24 --nproc-ctrl $SENS/control/nproc_grid_$ARM --mem-min-gb 40) || { log "fine grids failed"; exit 1; }
    complete $FINE $STL || { log "fine grids incomplete"; exit 1; }
    touch $GR/fine.done
    log "fine grids done"
  fi
  if [ ! -e $GR/wide.done ]; then
    log "wide grids ($(tr ',' '\n' < $WDL | wc -l) station-phases)"
    (cd $CODE && $MPY $W/b4_wide_grids.py $TIME --root $GR --stations "$(tr -d '\n' < $WDL)" \
       --nproc 24 --nproc-ctrl $SENS/control/nproc_grid_$ARM --mem-min-gb 40) || { log "wide grids failed"; exit 1; }
    complete $WIDE $WDL || { log "wide grids incomplete"; exit 1; }
    touch $GR/wide.done
    log "wide grids done"
  fi
  if [ ! -e $GMD5 ]; then
    (cd $GR && find $TIME wide_$TIME -maxdepth 1 -name 'cascadia3d.*.time.*' -print0 | sort -z |
       xargs -0 -n 64 -P 4 md5sum | sort -k2 > $GMD5.partial) && mv $GMD5.partial $GMD5
    log "grid md5 list $GMD5: $(wc -l < $GMD5) files"
  fi
fi

export V6_ROOT=$AR V6_FINE=$FINE V6_WIDE=$WIDE V6_OBS=$OBSD V6_GRID_MD5=$GMD5 V6_SCHEDULE=9999,16 V6_MEM_MIN_GB=40
R="$PY $W/b4_v6_reloc.py"
$R plan $AR --nproc 12 || { log "plan failed"; exit 1; }
for k in 0 1 2; do
  $R nll $AR $k --nproc 24 || { log "it$k failed"; exit 1; }
  if [ $k -lt 2 ]; then $R lss $AR $k --nproc 16 || { log "g$k failed"; exit 1; }; fi
done
touch $AR/DONE
log "arm done"
