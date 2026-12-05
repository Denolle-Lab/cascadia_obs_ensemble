#!/bin/bash
# Catalog v6.2 after the NonLinLoc chain (brief v62 steps 5-6; D-B122). Nothing is registered or uploaded.
#   1 jackknife  b4_v62_jackknife.py plan + nll as soon as the final SSST pass it2 exists (stage ssst16 of the chain;
#                runs while the chain does coherence), flag once the chain's acceptance stage is done (proposed D-B139)
#   2 catalog    STAGING/catalog_b4_v6.2.csv = the chain catalog (after its magnitudes stage) + the jackknife columns
#   3 accept0    acceptance report without the clustering (STAGING/acceptance_v6.2.html)
#   4 bundle     catalog_version.py 6.2 --test STAGING/bundle_test (the registration build, written only there);
#                STAGING/cascadia_catalog_v6.2.csv + README copied from it; the v6.2 magnitude table's md5 is passed
#                through params (catalog_versions.v6_2_magnitudes_md5, set here in the worktree's params.yaml)
#   5 mc         Mc maps of the v6.2 hypocentres (v4_mc_maps.py --stage compute, as the v6.1 pipeline)
#   6 clusters   nearest-neighbour clustering, v6.1 recipe, main run with the v6.1 thresholds (--thr-from)
#   7 accept     acceptance report with the clustering summary (replaces accept0)
# Resumable: STATE lists the steps done. Detached:
#   setsid nohup bash workflow/10_tomography/b4_v62_post.sh >> /wd4/mdenolle_v62/run/post.log 2>&1 < /dev/null &
set -uo pipefail
CODE=/home/mdenolle/wt_v62
W=$CODE/workflow/10_tomography
R6=${V6_ROOT:-/wd4/mdenolle_v62/run}
ROOT=$R6/v62
JK=$R6/jackknife
ST=/wd1/mdenolle_data/catalog_v6/v6.2_staging
CHAIN_STATE=$R6/b4_v6_relocate.state
STATE=$R6/b4_v62_post.state
CAT=$R6/catalog/catalog_b4_v6.2.csv
MAGTAB=/wd1/mdenolle_data/magnitude_converged/v6.2/cascadia_catalog_v6.2_magnitudes_converged.csv
PICKS_GZ=/wd1/mdenolle_data/catalog_v6/v6.1/Cascadia_picks_catalog_v4.1tc.csv.gz   # same picks as v6.1 (v4.1tc)
V61CLU=/wd1/mdenolle_data/catalog_v6/v6.1_analysis/clusters
ENV=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default
PY="env LD_LIBRARY_PATH=$ENV/lib $ENV/bin/python"
export V6_ROOT=$R6 V6_SCHEDULE=9999,16 VERSION=0.4.3 TIME=time_v6_v0.4.3 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
log() { echo "$(date '+%F %T') [v62-post] $*"; }
done_step() { grep -qx "$1" "$STATE" 2>/dev/null; }
mark() { echo "$1" >> "$STATE"; log "step $1 done"; }
wait_chain() {   # wait until the chain has marked stage $1
  local n=0
  until grep -qx "$1" "$CHAIN_STATE" 2>/dev/null; do
    [ $((n % 12)) = 0 ] && log "waiting for chain stage $1 (last: $(tail -1 $CHAIN_STATE 2>/dev/null))"
    n=$((n + 1)); sleep 300
  done
}
mkdir -p $ST $JK
exec 7> $R6/b4_v62_post.lock
flock -n 7 || { log "another post chain holds $R6/b4_v62_post.lock"; exit 1; }
log "start (root $ROOT, staging $ST)"

if ! done_step jk_nll; then
  wait_chain ssst16
  $PY $W/b4_v62_jackknife.py plan $ROOT $JK && $PY $W/b4_v62_jackknife.py nll $ROOT $JK --nproc 24 || { log "jackknife failed"; exit 1; }
  mark jk_nll
fi
wait_chain acceptance
if ! done_step jk_flag; then
  $PY $W/b4_v62_jackknife.py flag $ROOT $JK || exit 1
  mark jk_flag
fi
if ! done_step catalog; then
  $PY - $CAT $JK/jackknife_flags.csv $ST/catalog_b4_v6.2.csv <<'EOF' || exit 1
import sys
sys.path.insert(0, "/home/mdenolle/wt_v62/workflow/10_tomography")
import pandas as pd
from manifest import write_manifest
cat, jk, out = sys.argv[1:4]
c = pd.read_csv(cat, low_memory=False)
j = pd.read_csv(jk)[["ID", "depth_jackknife", "jackknife_reason", "jackknife_station", "jackknife_station_km", "dz_jk_km"]]
n0 = len(c)
c = c.merge(j, on="ID", how="left")
assert len(c) == n0
located = c.loc_source.eq("nll3d")
c.loc[located & c.depth_jackknife.isna(), "jackknife_reason"] = "not in the final SSST pass (deep or edge pass)"
c.loc[located & c.depth_jackknife.isna(), "depth_jackknife"] = "not_tested"
c.to_csv(out, index=False)
cnt = c.depth_jackknife.value_counts(dropna=False).to_dict()
write_manifest("b4_v62_catalog_b4", out.rsplit("/", 1)[0], inputs=[cat, jk], outputs=[out],
               params=dict(rule="chain catalog + jackknife columns (proposed D-B139); located events missing from the "
                                "jackknife table are deep or edge pass rows: not_tested"),
               counts={str(k): int(v) for k, v in cnt.items()})
print("staging B4 catalog", out, cnt)
EOF
  mark catalog
fi
accept() {
  $PY $W/b4_v62_acceptance.py --catalog $ST/catalog_b4_v6.2.csv --out $ST/acceptance_v6.2.html --label v6.2 \
    --jackknife $JK/jackknife_flags.csv --sens /wd4/mdenolle_v62/sens --mags $MAGTAB --tables $ST/acceptance_tables \
    --model $ST/models/cascadia_obs_tomo/v0.4.3.nc --ssst $ROOT --grid-manifest $R6/$TIME/b4_time_grids_$TIME.manifest.json "$@"
}
if ! done_step accept0; then accept || exit 1; mark accept0; fi
if ! done_step bundle; then
  h=$(md5sum < $MAGTAB | cut -c1-32)
  sed -i "s#^  v6_2_magnitudes_md5: .*#  v6_2_magnitudes_md5: $h   \# md5 of the v6.2 table (set by b4_v62_post.sh)#" $W/params.yaml
  rm -rf $ST/bundle_test
  (cd $W && $PY catalog_version.py 6.2 --test $ST/bundle_test) > $ST/bundle_test.log 2>&1 || { log "bundle test failed ($ST/bundle_test.log)"; exit 1; }
  cp $ST/bundle_test/bundle/v6.2/cascadia_catalog_v6.2.csv $ST/cascadia_catalog_v6.2.csv.tmp && mv $ST/cascadia_catalog_v6.2.csv.tmp $ST/cascadia_catalog_v6.2.csv
  cp $ST/bundle_test/bundle/v6.2/README*.md $ST/ 2>/dev/null
  log "staging catalog $ST/cascadia_catalog_v6.2.csv md5 $(md5sum < $ST/cascadia_catalog_v6.2.csv | cut -c1-32)"
  mark bundle
fi
if ! done_step mc; then
  mkdir -p $ST/analysis/mc_maps
  (cd $CODE && $PY workflow/06_analysis/v4_mc_maps.py --stage compute --nproc 8 --label v6.2 --exclude-flagged \
     --catalog $ST/cascadia_catalog_v6.2.csv --picks $PICKS_GZ --out $ST/analysis/mc_maps) > $ST/analysis/mc_maps.log 2>&1 ||
    { log "Mc maps failed ($ST/analysis/mc_maps.log)"; exit 1; }
  mark mc
fi
if ! done_step clusters; then
  mkdir -p $ST/analysis/clusters
  (cd $CODE && $PY workflow/06_analysis/v51_clusters_zbz.py --catalog v6.2 --steps main,shuffle,variants,nulls,checks,compare \
     --workers 8 --out $ST/analysis/clusters --big $ST/analysis/clusters --mcb $ST/analysis/mc_maps/mc_regional.csv \
     --thr-from $V61CLU/thresholds_zbz.csv) > $ST/analysis/clusters.log 2>&1 || { log "clustering failed ($ST/analysis/clusters.log)"; exit 1; }
  (cd $CODE && $PY workflow/06_analysis/v4_mc_maps.py --stage plot --label v6.2 --exclude-flagged --catalog $ST/cascadia_catalog_v6.2.csv \
     --picks $PICKS_GZ --zbz $ST/analysis/clusters/completeness_b_df.csv --out $ST/analysis/mc_maps) >> $ST/analysis/mc_maps.log 2>&1 ||
    log "Mc map plots failed (not blocking; $ST/analysis/mc_maps.log)"
  mark clusters
fi
if ! done_step accept; then accept --clusters $ST/analysis/clusters || exit 1; mark accept; fi
log "finished: $ST/acceptance_v6.2.html"
