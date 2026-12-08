#!/bin/bash
# D-B162 rebuild chain (PI Marine Denolle, 2026-12-07 05:22 PST; DECISIONS.md commit ea362586 on tomo/tiles).
# One detached, resumable driver for the rebuild with the 1 km tomoDD ray-bending floor:
#   s1_p4          P-4 station corrections recomputed with the mins-1 build: the four <tile>_v2 tables (+ ridges_north_v2
#                  for the D-B161 pilot) and M0 v4's own table (margin_m0_v4 and its noise-floor copy: full M0 inputs);
#                  every table checked against v0.4.2 (b2_v044_verify_inputs.py --kind p4)
#   s2_m0v4        M0 v4 (+ noise floor): floor, inputs check, bounds-checked check01, inversion d200_s480, gates
#   s3_tiles       the four tiles (mendocino_gorda_c_m0g, blanco_m0g, oregon_m0f, washington_m0g) + noise-floor copies
#                  from the new M0: inputs, floor, inputs check (--kind tile), check01, inversion, gates; summaries
#   s4_merge_v044  merge (product_v044, v0.4.2 rules and masks) + noise-floor merge, product v0.4.4 staged in
#                  /wd1/mdenolle_data/tomo_v1/staging_v0.4.4 (not registered), staging provenance JSON, gates
#   s5_restests    resolution tests of the four production tiles (b2_res_pipeline_v044.sh, caps 20/20/12/12 = 64),
#                  mask comparison with the v0.3.1-tile masks, dry-run merge with the new masks (never staged)
#   s6_v051        start model v0.5.1 = v0.5.0 recipe on v0.4.4 (model/start-v051, b4_v62_model.py build --base-version
#                  0.4.4 --base-store staging) + NLL fields, qc, tomoDD nodes; base-swap check against v0.5.0
#   s7_nll_grids   NonLinLoc travel-time grids in the model V63_MODEL (v0.4.4 default, v0.5.1 or v0.5.2; D-B164 b,
#                  D-B165) once its literature model gate G1 lets it go ahead (gate/v<model>/g1.json): the v6 chain
#                  (b4_v6_relocate.sh, reloc/v62 code on model/start-v051, or model/start-v052 for v0.5.2) stages
#                  surface .. gridcheck, scratch /wd4/mdenolle_v63/run (v0.4.4), /wd4/mdenolle_v63_v051/run (v0.5.1)
#                  or /wd4/mdenolle_v63_v052/run (v0.5.2)
#   s8_reloc_v63   after the G1 gate of the grid field itself (gate/v<model>_grids/g1.json, D-B164 b), the same chain
#                  obs .. acceptance (v6.1 recipe: schedule 9999,16, coherence, v4.1tc picks, v6.1 event
#                  flags; D-B128 path-scaled SSST) -> catalog v6.3 copied to /wd1/mdenolle_data/catalog_v6/v6.3_staging,
#                  b4_v62_acceptance.py against v6.1
#   s9_acceptance  depth acceptance of v6.3 next to v6.1, v4, v4.1, v4B (private: v4B) ->
#                  /wd1/mdenolle_data/paper_plan/cascade_driven/rebuild_mins1/acceptance
#
# Launch (detached; survives a lost session):
#   cd / && setsid nohup bash /wd1/mdenolle_data/tomo_v1/rebuild_mins1/run_chain.sh \
#       > /wd1/mdenolle_data/tomo_v1/rebuild_mins1/logs/driver.log 2>&1 < /dev/null &
# The driver runs from a private copy (<R1>/.run_chain_running.sh; edits of run_chain.sh never reach a running driver).
# Environment:
#   RESUME_FROM=<step>  start at this step (every earlier step must be DONE); default: the first step not DONE
#   STOP_AFTER=<step>   stop cleanly after this step (default s9_acceptance)
#   DRY_RUN=1           check every step's inputs, outputs, binaries and code, print the commands; write nothing but
#                       the log (no markers, no folders, no lock)
#   PIN_UPDATE=1        accept new HEADs of the two code branches (the first launch of s2 pins them in <R1>/code_pins;
#                       every later step refuses other code unless this is set)
#   V63_MODEL=0.4.4|0.5.1|0.5.2  model v6.3 is relocated in (D-B164 b, D-B165; default 0.4.4): 0.4.4 = staging_v0.4.4
#                       store, scratch /wd4/mdenolle_v63/run; 0.5.1 = start_model_v0.5.1/models store (s6), scratch
#                       /wd4/mdenolle_v63_v051/run; 0.5.2 = start_model_v0.5.2/models store (built outside the chain by
#                       v052/scripts/build_v052.sh, range check PASS), scratch /wd4/mdenolle_v63_v052/run, relocation
#                       code model/start-v052 (wt_model052: the product's oceanic_rule names variant S052, which only
#                       that branch implements; relaunch once with PIN_UPDATE=1 to pin it). s7 and s8 refuse to start
#                       unless the G1 gate record of that model
#                       (s7: gate/v<model>/g1.json; s8: gate/v<model>_grids/g1.json, the runner on <R63>/work_<TIME>)
#                       says PASS, or EXPLAIN with gate/<label>/explain.md (the tested explanations)
#                       v0.5.1 and v0.5.2 grids are built in the default pixi env (the env that wrote v<model>_nll;
#                       md5 identity)
#   V63_GATE_OVERRIDE=D-Bnnn  only for a recorded PI decision that overrides a G1 STOP (D-B164 b); logged in STATUS.md
# Hold: touch <R1>/HOLD (or <R1>/HOLD_<step>) and the driver stops cleanly before the next step (or before that step).
# Stop now: kill -TERM -<pgid> (the process group of the driver, in markers/<step>.RUNNING): the step is marked FAILED.
# Restart a FAILED step: read its log, fix the cause, then relaunch the same command; finished jobs are kept. To redo a
# job from scratch rename its folder to <folder>_failed_<date> (never delete). Never delete run_chain.lock: if a
# relaunch says the lock is busy, child jobs of the old driver still run (pgrep -g <pgid>).
# A stop of s6 at the plate-top inversion check (b4_v62_model.py) is a science result to report, not a driver bug.
# The v6.3 scratch root /wd4/mdenolle_v63/run (about 640 GB; /wd1 keeps 500 GB free, D-B126 precedent) holds only
# reproducible intermediates; the catalog products are copied to catalog_v6/v6.3_staging.
# Markers <R1>/markers/<step>.{STARTED,RUNNING,DONE,FAILED}; logs <R1>/logs/<step>.log (+ per-job logs under it);
# driver log: stdout of the launch (<R1>/logs/driver.log from s2 on; s1 wrote <R1>/run_chain.log); one dated line per launch, finish and failure in the handoff STATUS.md.
# A DONE step is never rerun (its products are never overwritten). A failed step is resumed by relaunching: finished
# jobs inside it pass their done-checks and are kept, half-written runs are moved aside to <dir>.partial.<epoch>.
# Every output folder of a step must not exist when the step first starts (STARTED marker absent), and no output may lie
# under a protected folder (v0.4.2 runs, model store, staging_v0.4.2, frozen sources, tomo_v1/bin, v0.5.0, v6.1,
# pilot runs): the step fails before writing anything.
# Impossible results (NaN, events above the surface or the floor, negative travel times) stop the step: they are
# counted and reported by the gates, never clamped, moved or dropped (hard rule 3).
set -euo pipefail

# ------------------------------------------------------------------ fixed names
R1=/wd1/mdenolle_data/tomo_v1/rebuild_mins1
if [ -z "${RUN_CHAIN_COPY:-}" ]; then      # run from a private copy: an edit of run_chain.sh never reaches a running driver
  _c=$R1/.run_chain_running.sh; [ "${DRY_RUN:-0}" != 1 ] || _c=$R1/.run_chain_running_dry.sh
  cp "$0" $_c.tmp && mv -f $_c.tmp $_c     # rename: a copy being executed keeps its own file
  RUN_CHAIN_COPY=$(realpath "$0") exec bash $_c "$@"
fi
SRC_DRIVER=$RUN_CHAIN_COPY
DRY=${DRY_RUN:-0}
STOP_AFTER=${STOP_AFTER:-s9_acceptance}
RESUME=${RESUME_FROM:-}
PINUP=${PIN_UPDATE:-0}
# clean environment: no variable a child script reads may leak in from the launching shell
unset RUN_CHAIN_COPY DRY_RUN RESUME_FROM PIN_UPDATE
export -n STOP_AFTER
unset CODE ROOT TIME OBS PICKS PICKS_MD5 EVENTS CC FORCE ENV MENV V4 AMPS CASCADIA_MAIN CASCADIA_WD1 CATALOG DATA NAME \
      SUFFIX B4_COPY B4_SURFACE_DIR MIN_FREE_GB SMOKE_TILES TILES_ARG MAGDATA PUBLISH_BRANCH NPROC_NLL NPROC_GRID \
      TOMODD_RUNS TOMO_RES_DAMP TOMO_RES_SMOOTH TOMO_SPIKE_PLACEMENT TOMO_RES_REGION V044_GATES_OUT MODEL_STORE \
      VERSION CATVER B2_PIPELINE_COPY BASE_BRANCH DAMP MAXJ MS SMOOTH SPIKES_ONLY B2_SUMMARY_OUT V62_INV_CHECK
for _v in $(compgen -e | grep '^V6_' || true); do unset $_v; done
# numpy / BLAS threads of the Python steps (results unchanged; tomoDD links no OpenMP or BLAS)
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
WT=/home/mdenolle/wt_mins1                 # branch tomo/mins1-rebuild (v0.4.2 chain code + D-B162 params)
WM=/home/mdenolle/wt_model051              # branch model/start-v051 (v0.5.0 builder + reloc/v62 chain, D-B162 patch)
W=$WT/workflow/10_tomography
WMW=$WM/workflow/10_tomography
ENV=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default
MENV=/home/mdenolle/wt_tomo_res/.pixi/envs/models      # zarr + netCDF4 (merge, product, grids), as v0.4.1 / v0.4.2
export LD_LIBRARY_PATH=$ENV/lib
PY="nice -n 10 $ENV/bin/python"
MPY="env LD_LIBRARY_PATH=$MENV/lib nice -n 10 $MENV/bin/python"
NEW=$R1/b2_tomodd                          # = params tomodd.runs on tomo/mins1-rebuild
OUT=$R1/v044                               # = params v044.out
STG=/wd1/mdenolle_data/tomo_v1/staging_v0.4.4          # = params v044.staging (store root for MODEL_STORE)
OLD=/wd1/mdenolle_data/tomo_v1/b2_tomodd               # v0.4.2 runs (read only)
V042=/wd1/mdenolle_data/tomo_v1/v042                   # v0.4.2 merge and product work (read only)
B26=/wd1/mdenolle_data/tomo_v1/src/frozen_2026-12-07_mins1/from_2026-11-26_inv/bin
BUILD_DONE=$R1/build_checks/build_mins1.DONE
FWD_DONE=$R1/build_checks/fwd_checks.DONE
S051=$R1/start_model_v0.5.1
S052=$R1/start_model_v0.5.2                # D-B165: built by paper_plan/.../rebuild_mins1/v052/scripts/build_v052.sh, not by s6
V052_BUILD_DONE=/wd1/mdenolle_data/paper_plan/cascade_driven/rebuild_mins1/v052/logs/build_v052.DONE
V052_RANGE=/wd1/mdenolle_data/paper_plan/cascade_driven/rebuild_mins1/v052/build_checks/rangecheck_v052/range_check.json
WM051=/home/mdenolle/wt_model051           # s6 builds v0.5.1 with this branch only
PLATE050=/wd1/mdenolle_data/model_v050_staging/plate_v0.5.0.nc
PLATE050_SHA=5a585397ee79a7d3d63b8425c0a08a9a3f7f5a314dec58f2a764aea070bd4ee1
V050=/wd1/mdenolle_data/model_v050_staging/models/cascadia_obs_tomo/v0.5.0.nc
# D-B164 (b): the model of v6.3. One scratch root per model, so the s7 STARTED marker (its output list) refuses a
# model switch after s7 has started; the catalog staging (STG63) is the same for either model.
V63_MODEL=${V63_MODEL:-0.4.4}
V63_GATE_OVERRIDE=${V63_GATE_OVERRIDE:-}
export -n V63_MODEL V63_GATE_OVERRIDE
case $V63_MODEL in
  0.4.4) V63_STORE=$STG                       # staging_v0.4.4 (s4): cascadia_obs_tomo/v0.4.4.nc, no NLL field (built at s7)
         R63=/wd4/mdenolle_v63/run            # v6.3 scratch (about 640 GB; /wd1 must keep 500 GB free: D-B126 precedent)
         V63_MENV=$MENV                       # grids stage env = the env it builds its own identity reference in
         V63_DESC="model v0.4.4 (tomoDD ray-bending floor 1 km, P-4 rebuilt)" ;;
  0.5.1) V63_STORE=$S051/models               # s6: cascadia_obs_tomo/v0.5.1.nc + v0.5.1_nll (the grids' identity reference)
         R63=/wd4/mdenolle_v63_v051/run
         # grids stage in the env that wrote v0.5.1_nll (s6: $PY, default env, numpy 1.26). The 'models' env (numpy 2.5)
         # builds the same field up to 1 float32 ULP in a few tens of 120 million cells, which changes the md5 that
         # b4_v6_relocate.sh stage_grids checks against v0.5.1_nll: the grids would be built and then refused
         # (gate/env_check, gate/prep.md). b4_v6_relocate.sh reads MENV=${MENV:-<models env>}.
         V63_MENV=$ENV
         V63_DESC="start model v0.5.1 (the v0.5.0 recipe on v0.4.4: oceanic plate column where v0.4.4 is unresolved offshore; D-B162, D-B164)" ;;
  0.5.2) V63_STORE=$S052/models               # cascadia_obs_tomo/v0.5.2.nc + v0.5.2_nll (written in the default env)
         R63=/wd4/mdenolle_v63_v052/run
         V63_MENV=$ENV
         # the grids stage rebuilds the field from the product's oceanic_rule (variant S052: forearc_ramp front_ocean,
         # wedge_law_bsf_km), implemented only on model/start-v052; its reloc/v62 chain code equals model/start-v051's
         WM=/home/mdenolle/wt_model052; WMW=$WM/workflow/10_tomography
         V63_DESC="start model v0.5.2 (the v0.5.0 recipe on v0.4.4 with the corrected forearc-wedge rule, variant S052; D-B162, D-B164, D-B165)" ;;
  *) echo "V63_MODEL must be 0.4.4, 0.5.1 or 0.5.2 (got '$V63_MODEL')" >&2; exit 1 ;;
esac
V63_TIME=time_v6_v$V63_MODEL              # the v6 chain's TIME for this model (b4_v6_relocate.sh: time_v6_v<VERSION>)
G1DIR=/wd1/mdenolle_data/paper_plan/cascade_driven/rebuild_mins1/gate   # literature model gate records (D-B164 a)
STG63=/wd1/mdenolle_data/catalog_v6/v6.3_staging
FLAGS61=/wd1/mdenolle_data/reloc_v61/flags/event_flags_v61.csv
V61CAT=/wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv
REPD=/wd1/mdenolle_data/paper_plan/cascade_driven/rebuild_mins1
ACC=$REPD/acceptance
ACC_SCRIPTS=$REPD/acceptance_scripts       # private scoring code (reads v4B): copied into $ACC/scripts at s9
ST=$REPD/STATUS.md                          # handoff file, append only
MK=$R1/markers
LG=$R1/logs
STEPS=(s1_p4 s2_m0v4 s3_tiles s4_merge_v044 s5_restests s6_v051 s7_nll_grids s8_reloc_v63 s9_acceptance)
TILES=(washington mendocino_gorda_c oregon blanco)       # longest first
declare -A REG=([washington]=washington_m0g [mendocino_gorda_c]=mendocino_gorda_c_m0g [oregon]=oregon_m0f [blanco]=blanco_m0g)
declare -A SM=([washington]=480 [mendocino_gorda_c]=480 [oregon]=480 [blanco]=20)
declare -A MAXJ=([washington]=20 [mendocino_gorda_c]=20 [oregon]=12 [blanco]=12)
P4REG=(blanco_v2 mendocino_gorda_c_v2 oregon_v2 washington_v2 ridges_north_v2)
P1REG=(blanco_v2 mendocino_gorda_c_v2 oregon_v2 washington_v2 ridges_north_v2 margin_m0_v2)
PROTECTED=(/wd1/mdenolle_data/tomo_v1/b2_tomodd /wd1/mdenolle_data/tomo_v1/models /wd1/mdenolle_data/tomo_v1/v042
           /wd1/mdenolle_data/tomo_v1/v041_floor /wd1/mdenolle_data/tomo_v1/src /wd1/mdenolle_data/tomo_v1/bin
           /wd1/mdenolle_data/model_v050_staging /wd1/mdenolle_data/catalog_v6/v6.1 /wd1/mdenolle_data/reloc_v61
           /wd1/mdenolle_data/magnitude_converged /wd4/mdenolle_pilot /wd4/mdenolle_pilot_mins /wd4/mdenolle_model05
           /wd4/mdenolle_v62 /wd1/mdenolle_data/catalog_v6/v6.2_staging /wd1/mdenolle_data/reloc_v6
           /wd1/mdenolle_data/catalog_v6/v6.0 /wd1/mdenolle_data/catalog_v6/v6.0_analysis
           /wd1/mdenolle_data/catalog_v6/v6.1_analysis /wd1/mdenolle_data/catalog_v6/_staging_v6.1
           /wd1/mdenolle_data/catalog_v6/catalog_v6.zip /wd4/mdenolle_pilot_m1 /wd4/mdenolle_pilot_p6x
           /wd4/mdenolle_depthalt /home/mdenolle/cascadia_obs_ensemble /home/mdenolle/wt_tomo_res $S052)
PINS=$R1/code_pins
CUR=""

now() { date '+%F %H:%M %Z'; }
log() { echo "$(date '+%F %T') [run_chain${CUR:+ $CUR}] $*"; }
st() { [ "$DRY" = 1 ] || echo "- $(now): [D-B162 chain${CUR:+ $CUR}] $*" >> $ST; }
die() { log "ERROR: $*"; exit 1; }
idx() { local i; for i in "${!STEPS[@]}"; do [ "${STEPS[$i]}" = "$1" ] && { echo $i; return 0; }; done; echo -1; }
pfx_protected() {   # 0 if the path is (under) a protected folder
  local p q; p=$(realpath -m "$1")
  for q in "${PROTECTED[@]}"; do q=$(realpath -m "$q"); case "$p/" in "$q"/*) return 0 ;; esac; done
  return 1
}
fresh() {   # fresh STEP PATH...: on the step's first start every output must be new and outside the protected folders
  local s=$1; shift; local p
  for p in "$@"; do pfx_protected "$p" && die "output $p lies in a protected folder: refusing"; done
  if [ -e $MK/$s.STARTED ]; then
    [ "$(tail -n +2 $MK/$s.STARTED)" = "$(printf '%s\n' "$@")" ] ||
      die "outputs of $s differ from those of its first start ($MK/$s.STARTED): refusing"
    log "resumed step: outputs of the first start are this driver's ($(head -1 $MK/$s.STARTED))"; return 0; fi
  for p in "$@"; do [ -e "$p" ] && die "output $p exists and was not created by this driver's $s: refusing to write"; done
  [ "$DRY" = 1 ] && { log "DRY: outputs free: $*"; return 0; }
  { now; printf '%s\n' "$@"; } > $MK/$s.STARTED
}
aside() {   # move a half-written folder aside (only inside this chain's own roots)
  local p=$1
  case "$p" in $NEW/*|$OUT/*|$STG/*|$S051/*|$R63/*|$STG63/*|$ACC/*) ;; *) die "aside: $p is outside the chain roots" ;; esac
  [ -e "$p" ] && { mv "$p" "$p.partial.$(date +%s)"; log "moved half-written $p aside"; } || true
}
waitall() {   # waitall NAME PID...: wait for every PID, fail if any failed
  local name=$1; shift; local p bad=0
  for p in "$@"; do wait "$p" || bad=$((bad + 1)); done
  [ $bad = 0 ] || die "$name: $bad job(s) failed (logs in $LG/$CUR/)"
}
git_ok() {   # the code a step runs is committed, pushed and the pinned commit (provenance commits must not be -dirty)
  local wt=$1 br h pin; shift
  [ -z "$(git -C $wt status --porcelain -- "$@")" ] || die "uncommitted changes in $wt ($*)"
  [ -z "$(git -C $wt status --porcelain --untracked-files=no)" ] || die "modified tracked files in $wt: $(git -C $wt status --porcelain --untracked-files=no | head -3 | tr '\n' ' ')"
  br=$(git -C $wt branch --show-current); h=$(git -C $wt rev-parse HEAD)
  [ "$h" = "$(git -C $wt rev-parse origin/$br 2>/dev/null)" ] || die "$wt: HEAD of $br is not pushed"
  pin=$(awk -v w=$wt '$1 == w {print $2}' $PINS 2>/dev/null || true)
  [ -z "$pin" ] || [ "$pin" = "$h" ] || die "$wt: HEAD $h is not the pinned commit $pin ($PINS); relaunch with PIN_UPDATE=1 to accept it"
  log "code $wt $br @ ${h:0:8}"
}
pin_code() {   # first real launch (or PIN_UPDATE=1): pin both code branches for the rest of the chain
  [ "$DRY" = 1 ] && return 0
  if [ ! -s $PINS ] || [ "$PINUP" = 1 ]; then
    { echo "$WT $(git -C $WT rev-parse HEAD)"; echo "$WM $(git -C $WM rev-parse HEAD)"; } > $PINS.tmp && mv -f $PINS.tmp $PINS
    st "code pinned ($PINS): tomo/mins1-rebuild $(git -C $WT rev-parse --short=8 HEAD), $(git -C $WM branch --show-current) $(git -C $WM rev-parse --short=8 HEAD)"
  fi
}
wt_params_ok() {   # params on tomo/mins1-rebuild still point at this chain's roots and binaries
  local got; got=$(cd $W && $ENV/bin/python -c "from manifest import load_params; P = load_params(); \
print(P['tomodd']['runs'], P['v044']['out'], P['v044']['staging'], P['v044']['binaries'])")
  [ "$got" = "$NEW $OUT $STG $B26" ] || die "params (tomodd.runs, v044.out, v044.staging, v044.binaries) are '$got', expected '$NEW $OUT $STG $B26'"
}
bins_ok() { ( cd $B26 && md5sum -c --quiet MD5SUMS ) || die "binaries in $B26 do not match MD5SUMS"; }
disk_ok() {   # disk_ok NEED_GB: /wd1 keeps 500 GB free (PI rule) after this step writes about NEED_GB
  local free; free=$(df -BG --output=avail /wd1 | tail -1 | tr -dc 0-9)
  [ "$free" -gt $((500 + $1)) ] || die "/wd1 has $free GB free: this step writes about $1 GB and 500 GB must stay free"
  log "/wd1: $free GB free (step needs about $1 GB; 500 GB reserve)"
}
verified() { [ -s "$1/inputs/verify_vs_v042.json" ] && grep -q '"problems": \[\]' "$1/inputs/verify_vs_v042.json"; }
finished() {   # finished REGION TAG: inversion done with exit 0 and back-transform
  local r=$NEW/$1/$2
  grep -q "exit 0" $NEW/$1/$2.log 2>/dev/null && [ -s $r/Output_Files/Vp_model.dat ] && [ -e $r/Output_Files/model_geo.npz ]
}
check01_ok() {
  local lg=$NEW/$1/check01.log s=$NEW/$1/inputs/surface.dat
  [ -e $lg ] && [ -e $s ] && [ $lg -nt $s ] && grep -q "exit 0" $lg
}
gate_ok() { [ -s "$OUT/gates/$1.json" ] && grep -q '"problems": \[\]' "$OUT/gates/$1.json"; }
g1_ok() {   # g1_ok LABEL NC [FIELD_DIR]: the literature model gate (D-B164) lets v6.3 go ahead (gate/<LABEL>/g1.json)
  # the record must be the consolidated-priors gate of this very product (path and sha256) and, with FIELD_DIR, of this
  # very field (md5 of field_1.<P|S>.buf); a record whose field differs from the model's NLL reference is refused
  local j=$G1DIR/$1/g1.json v
  if [ -n "$V63_GATE_OVERRIDE" ]; then
    [[ $V63_GATE_OVERRIDE =~ ^D-B[0-9]+$ ]] || die "V63_GATE_OVERRIDE '$V63_GATE_OVERRIDE' is not a decision number (D-Bnnn)"
    log "G1 gate $1 overridden by PI decision $V63_GATE_OVERRIDE"; st "G1 gate $1 overridden by PI decision $V63_GATE_OVERRIDE"
    return 0
  fi
  [ -s $j ] || die "no G1 gate record $j: run gate/g1_runner.py first (D-B164 a)"
  v=$($ENV/bin/python - $j "$2" "${3:-}" <<'EOF'
import hashlib, json, os, sys
j, nc, fd = sys.argv[1], sys.argv[2], sys.argv[3]
r = json.load(open(j))
def h(p, f):
    x = f()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            x.update(b)
    return x.hexdigest()
bad = []
if r.get("priors") != "/wd1/mdenolle_data/paper_plan/distill/consolidate/priors_cascadia.csv":
    bad.append(f"priors {r.get('priors')} (a sensitivity run, not the gate of record)")
if os.path.realpath(r.get("nc", "")) != os.path.realpath(nc) or r.get("nc_sha256") != h(nc, hashlib.sha256):
    bad.append(f"product {r.get('nc')} is not {nc} (or its sha256 changed)")
if r.get("identity_all_ok") is False:
    bad.append("the gated field differs from the model's NLL reference field (identity)")
if fd:
    got = {ph: h(f"{fd}/field_1.{ph}.buf", hashlib.md5) for ph in ("P", "S")}
    if r.get("field_md5") != got:
        bad.append(f"field md5 {r.get('field_md5')} is not that of {fd} {got}")
print(("BAD " + "; ".join(bad)) if bad else r["overall"])
EOF
) || die "unreadable $j"
  case $v in
    PASS) log "G1 gate $1: PASS ($j)" ;;
    EXPLAIN) [ -s $G1DIR/$1/explain.md ] ||
               die "G1 gate $1 is EXPLAIN: the tested explanations must be in $G1DIR/$1/explain.md (literature_gate.md section 6)"
             log "G1 gate $1: EXPLAIN, explanations $G1DIR/$1/explain.md" ;;
    BAD*) die "G1 gate record $j does not fit: ${v#BAD }" ;;
    *) die "G1 gate $1 is $v ($j): no relocation in this model (D-B164 b); only the PI overrides a STOP (V63_GATE_OVERRIDE=D-Bnnn)" ;;
  esac
}
J() { mkdir -p $LG/$CUR; echo "$LG/$CUR/$1.log"; }   # per-job log path

# ------------------------------------------------------------------ job helpers (tomoDD part)
job_inputs() {   # job_inputs REGION KIND [noise]: build inputs, (noise), floor when floored, verify against v0.4.2
  # Every command ends in `|| exit 1`: bash ignores set -e inside a subshell whose status is tested with ||, so the
  # subshell must stop by itself at the first failure (a failed check must never be followed by .verified_after).
  local r=$1 kind=$2 noise=${3:-} lg fl; lg=$(J inp_$r)
  # .verified_after is written only after the whole sequence (inputs, noise, floor when floored, verify) passed
  if verified $NEW/$r && [ "$(cat $NEW/$r/inputs/.verified_after 2>/dev/null)" = floor ]; then
    log "$r: inputs verified earlier"; return 0; fi
  fl=$(cd $W && $ENV/bin/python -c "from manifest import load_params; \
print('floored' if load_params()['tomodd']['regions']['$r'].get('floor_spacing_s') is not None else 'not_floored')") ||
    { log "FAILED inputs $r: cannot read the region's floor setting"; return 1; }
  case $fl in floored|not_floored) ;; *) log "FAILED inputs $r: floor setting '$fl'"; return 1 ;; esac
  ( cd $WT || exit 1
    rm -f $NEW/$r/inputs/.verified_after
    if [ ! -s $NEW/$r/inputs/summary.json ] || { [ -n "$noise" ] && [ ! -s $NEW/$r/inputs/noise.json ]; }; then
      aside $NEW/$r/inputs || exit 1
      aside $NEW/$r/station_corr_run || exit 1
      $PY $W/b2_tomodd_inputs.py $r || exit 1
      if [ -n "$noise" ]; then $PY $W/b2_v040_noise.py $r || exit 1; fi
    fi
    if [ $fl = floored ] && [ ! -e $NEW/$r/inputs/floor_check.json ]; then
      $PY $W/b2_tomodd_floor.py write $r || exit 1
      $PY $W/b2_tomodd_floor.py check $r || exit 1
    fi
    $PY $W/b2_v044_verify_inputs.py $r --kind $kind > $NEW/$r/inputs/verify_vs_v042.log 2>&1 ||
      { echo "verify FAILED: $(grep -A3 '"problems"' $NEW/$r/inputs/verify_vs_v042.json 2>/dev/null | tr -s ' \n' ' ')"; exit 1; }
    verified $NEW/$r || { echo "verify json without an empty problems list"; exit 1; }
    echo floor > $NEW/$r/inputs/.verified_after || exit 1
  ) >> $lg 2>&1 || { log "FAILED inputs $r (log $lg)"; return 1; }
  log "inputs $r verified ($kind)"
}
job_check01() {
  local r=$1 lg; lg=$(J chk_$r)
  check01_ok $r && { log "$r check01 passed earlier"; return 0; }
  ( cd $WT || exit 1; rm -rf "${NEW:?}/$r/check01" || exit 1
    $PY $W/b2_tomodd_run.py $r check01 --check > $NEW/$r/check01.log 2>&1
    grep -q "exit 0" $NEW/$r/check01.log ) >> $lg 2>&1 || { log "FAILED check01 $r ($NEW/$r/check01.log)"; return 1; }
  log "$r check01 passed (bounds-checked, floored)"
}
job_run() {   # job_run REGION TAG SMOOTH
  local r=$1 tag=$2 sm=$3 lg; lg=$(J run_${r}_$tag)
  if ! finished $r $tag; then
    aside $NEW/$r/$tag
    log "start $r/$tag (damp 200, smooth $sm $sm $((sm / 2)))"
    ( cd $WT && $PY $W/b2_tomodd_run.py $r $tag --damp 200 --smooth $sm $sm $((sm / 2)) > $NEW/$r/$tag.log 2>&1 &&
      $PY $W/b2_tomodd_backtransform.py $r $tag >> $NEW/$r/$tag.log 2>&1 ) || { log "FAILED run $r/$tag ($NEW/$r/$tag.log)"; return 1; }
  fi
  gate_ok run_${r}_$tag || ( cd $WT && $PY $W/b2_v044_gates.py run $r $tag ) >> $lg 2>&1 ||
    { log "FAILED gate run $r/$tag ($OUT/gates/run_${r}_$tag.json)"; return 1; }
  log "done $r/$tag: $($ENV/bin/python -c "import json, sys; print(json.dumps(json.load(open(sys.argv[1])).get('summary')))" $OUT/gates/run_${r}_$tag.json | cut -c1-300)"
}

# ------------------------------------------------------------------ steps
s1_p4() {
  [ -e $BUILD_DONE ] && [ -e $FWD_DONE ] || die "mins-1 build or forward checks not DONE ($BUILD_DONE, $FWD_DONE)"
  bins_ok
  git_ok $WT workflow/10_tomography data/tomo_v1/b2_merge
  local runs; runs=$(cd $W && $ENV/bin/python -c "from manifest import load_params; print(load_params()['tomodd']['runs'])")
  [ "$runs" = "$NEW" ] || die "params tomodd.runs is $runs, expected $NEW"
  fresh s1_p4 $NEW $OUT
  if [ "$DRY" = 1 ]; then
    for r in "${P1REG[@]}"; do [ -s $OLD/$r/p1_reference/region_picks_p1.parquet ] || die "no P-1 reference $OLD/$r"; done
    log "DRY: copy P-1 references of ${P1REG[*]} into $NEW; b2_tomodd_inputs.py + verify --kind p4 for ${P4REG[*]} margin_m0_v4 margin_m0_v4nf(+noise)"
    return 0
  fi
  mkdir -p $NEW $OUT/gates
  for r in "${P1REG[@]}"; do   # copies, not links: nothing in the new root can write through to a v0.4.2 file
    mkdir -p $NEW/$r/p1_reference
    [ -e $NEW/$r/p1_reference/region_picks_p1.parquet ] || cp --preserve=timestamps $OLD/$r/p1_reference/region_picks_p1.parquet $NEW/$r/p1_reference/
    cmp -s $OLD/$r/p1_reference/region_picks_p1.parquet $NEW/$r/p1_reference/region_picks_p1.parquet || die "P-1 copy $r differs"
  done
  log "P-1 references copied (${#P1REG[@]} files, cmp identical)"
  local pids=() r
  for r in "${P4REG[@]}" margin_m0_v4; do job_inputs $r p4 & pids+=($!); done
  waitall "P-4 tables" "${pids[@]}"
  job_inputs margin_m0_v4nf p4 noise || die "margin_m0_v4nf inputs"
  ( cd $WT && $PY - "$NEW" "$OUT" <<'EOF'
import json, sys
from pathlib import Path
import pandas as pd
new, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for r in ["blanco_v2", "mendocino_gorda_c_v2", "oregon_v2", "washington_v2", "ridges_north_v2", "margin_m0_v4", "margin_m0_v4nf"]:
    v = json.loads((new / r / "inputs" / "verify_vs_v042.json").read_text())
    for k, s in v["files"]["station_corr_change_s"].items():
        if s:
            rows.append(dict(region=r, group=k, **s))
    f = v["files"].get("forward_t_tomodd_new_minus_old_s") or {}
    for ph, s in f.items():
        if s:
            rows.append(dict(region=r, group=f"forward_{ph}", **s))
t = pd.DataFrame(rows)
t.to_csv(out / "p4_change_summary.csv", index=False)
print(t.to_string(index=False))
EOF
  ) > $(J p4_summary) 2>&1 || die "P-4 summary"
  log "P-4: 7 tables verified; change summary $OUT/p4_change_summary.csv"
}

s2_m0v4() {
  git_ok $WT workflow/10_tomography data/tomo_v1/b2_merge; wt_params_ok; bins_ok; disk_ok 10
  fresh s2_m0v4 $NEW/margin_m0_v4/check01 $NEW/margin_m0_v4/d200_s480 $NEW/margin_m0_v4nf/d200_s480
  for r in margin_m0_v4 margin_m0_v4nf; do [ -s $NEW/$r/inputs/summary.json ] || die "no inputs $r (s1_p4)"; done
  if [ "$DRY" = 1 ]; then
    log "DRY: floor write/check + verify --kind p4 margin_m0_v4[nf]; check01 (bounds-checked, floored); b2_tomodd_run.py margin_m0_v4[nf] d200_s480 --damp 200 --smooth 480 480 240 + back-transform; gates"
    return 0
  fi
  local pids=()
  job_inputs margin_m0_v4 p4 & pids+=($!)
  job_inputs margin_m0_v4nf p4 noise & pids+=($!)
  waitall "M0 floor + verify" "${pids[@]}"
  job_check01 margin_m0_v4 || die "M0 check01"
  pids=()
  job_run margin_m0_v4 d200_s480 480 & pids+=($!)
  job_run margin_m0_v4nf d200_s480 480 & pids+=($!)
  waitall "M0 inversions" "${pids[@]}"
}

tile_pipeline() {
  local t=$1 r=${REG[$1]} sm=${SM[$1]} p=()
  job_inputs $r tile & p+=($!)
  job_inputs ${r}nf tile noise & p+=($!)
  waitall "$t inputs" "${p[@]}"
  job_check01 $r || return 1
  p=()
  job_run $r d200_s$sm $sm & p+=($!)
  job_run ${r}nf d200_s$sm $sm & p+=($!)
  waitall "$t inversions" "${p[@]}"
}

s3_tiles() {
  git_ok $WT workflow/10_tomography data/tomo_v1/b2_merge; wt_params_ok; bins_ok; disk_ok 10
  local outs=() t
  for t in "${TILES[@]}"; do outs+=($NEW/${REG[$t]} $NEW/${REG[$t]}nf); done
  fresh s3_tiles "${outs[@]}"
  finished margin_m0_v4 d200_s480 && finished margin_m0_v4nf d200_s480 || die "M0 runs not finished (s2_m0v4)"
  for t in "${TILES[@]}"; do [ -s $NEW/${t}_v2/inputs/station_corr.csv ] || die "no P-4 table $t (s1_p4)"; done
  if [ "$DRY" = 1 ]; then
    for t in "${TILES[@]}"; do log "DRY: $t: b2_tomodd_inputs.py ${REG[$t]} / ${REG[$t]}nf (+noise), floor, verify --kind tile, check01, runs d200_s${SM[$t]}, gates"; done
    return 0
  fi
  local pids=()
  for t in "${TILES[@]}"; do tile_pipeline $t & pids+=($!); done
  waitall "tiles" "${pids[@]}"
  # summaries of the production runs only (exact tags), outside the tracked v0.4.1/v0.4.2 records (B2_SUMMARY_OUT);
  # <runs>/<region>/summary_runs.csv is kept as summary_runs_s3.csv (s5's scan summary rewrites it for its 4 tiles)
  local regs=(margin_m0_v4:d200_s480 margin_m0_v4nf:d200_s480) lg x r; lg=$(J summaries)
  for t in "${TILES[@]}"; do regs+=(${REG[$t]}:d200_s${SM[$t]} ${REG[$t]}nf:d200_s${SM[$t]}); done
  for x in "${regs[@]}"; do
    r=${x%%:*}
    ( cd $WT && B2_SUMMARY_OUT=$OUT/summaries/s3_tiles $PY $W/b2_tomodd_summary.py $r "${x#*:}" ) >> $lg 2>&1 || die "summary $r"
    cp -p $NEW/$r/summary_runs.csv $NEW/$r/summary_runs_s3.csv
  done
  log "summaries written (${#regs[@]} regions; $OUT/summaries/s3_tiles)"
}

s4_merge_v044() {
  git_ok $WT workflow/10_tomography data/tomo_v1/b2_merge; wt_params_ok; disk_ok 5
  fresh s4_merge_v044 $OUT/product $OUT/noise $STG
  local t; for t in "${TILES[@]}"; do finished ${REG[$t]} d200_s${SM[$t]} && finished ${REG[$t]}nf d200_s${SM[$t]} || die "tile $t not finished"; done
  if [ "$DRY" = 1 ]; then
    log "DRY: models env b2_merge.py --product product_v044 --dry-run $OUT/product/merged_v044.nc; product_v044nf -> $OUT/noise/merged_v044nf.nc; gates vs $V042; b2_model_v044.py nodes + provenance -> $STG; gate product"
    return 0
  fi
  mkdir -p $OUT/product $OUT/noise
  local lg; lg=$(J merge)
  if ! gate_ok merge_merged_v044; then
    aside $OUT/product/merged_v044.nc
    ( cd $WT && $MPY $W/b2_merge.py --product product_v044 --dry-run $OUT/product/merged_v044.nc ) >> $lg 2>&1 || die "merge (log $lg)"
    ( cd $WT && $PY $W/b2_v044_gates.py merge $OUT/product/merged_v044.nc $V042/product/merged_v042.nc ) >> $lg 2>&1 || die "merge gate"
  fi
  if ! gate_ok merge_merged_v044nf; then
    aside $OUT/noise/merged_v044nf.nc
    ( cd $WT && $MPY $W/b2_merge.py --product product_v044nf --dry-run $OUT/noise/merged_v044nf.nc ) >> $lg 2>&1 || die "merge_nf (log $lg)"
    ( cd $WT && $PY $W/b2_v044_gates.py merge $OUT/noise/merged_v044nf.nc $V042/noise/merged_v042nf.nc ) >> $lg 2>&1 || die "merge_nf gate"
  fi
  lg=$(J product)
  if [ ! -s $OUT/product/nodes_written.json ]; then
    [ -e $STG/cascadia_obs_tomo/v0.4.4.nc ] && die "$STG/cascadia_obs_tomo/v0.4.4.nc exists without nodes_written.json: trace before rerunning"
    ( cd $WT && $MPY $W/b2_model_v044.py nodes ) >> $lg 2>&1 || die "product nodes (log $lg)"
  fi
  [ -e $STG/cascadia_obs_tomo/v0.4.4.provenance.json ] || ( cd $WT && $MPY $W/b2_model_v044.py provenance ) >> $lg 2>&1 || die "provenance"
  ( cd $WT && $PY $W/b2_v044_gates.py product ) >> $lg 2>&1 || die "product gate"
  local a b; a=$(md5sum < $OUT/product/lattice_1km.npz | cut -c1-32); b=$(md5sum < $V042/product/lattice_1km.npz | cut -c1-32)
  if [ $a = $b ]; then log "lattice_1km.npz md5 $a = v0.4.2's"
  else   # the lattice is geometry only (surface, offshore mask): its arrays must equal v0.4.2's
    $ENV/bin/python -c "import sys, numpy as np; a, b = np.load(sys.argv[1]), np.load(sys.argv[2]); \
sys.exit(0 if sorted(a.files) == sorted(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files) else 1)" \
      $OUT/product/lattice_1km.npz $V042/product/lattice_1km.npz || die "lattice_1km.npz differs from v0.4.2's (md5 $a vs $b, arrays differ)"
    log "lattice_1km.npz md5 $a differs from v0.4.2's $b, arrays identical"
  fi
  cp -p $OUT/product/nodes_written.json $STG/
  ( cd $STG && find . -type f ! -name SHA256SUMS ! -path './cascadia_obs_tomo/v0.4.4.zarr/*' -print0 | sort -z | xargs -0 sha256sum ) > $STG/SHA256SUMS
  st "v0.4.4 staged (not registered): $STG/cascadia_obs_tomo/v0.4.4.nc sha256 $(sha256sum < $STG/cascadia_obs_tomo/v0.4.4.nc | cut -c1-16); gates $OUT/gates/gates.md"
}

s5_restests() {
  git_ok $WT workflow/10_tomography data/tomo_v1/b2_merge; wt_params_ok; bins_ok
  local outs=() t
  for t in "${TILES[@]}"; do outs+=($NEW/${REG[$t]}/res_tests $WT/data/tomo_v1/b2_res_tests/${REG[$t]}); done
  fresh s5_restests "${outs[@]}"
  [ -e $MK/s4_merge_v044.DONE ] || die "s4_merge_v044 not DONE (D-B162 order: merge before the resolution tests)"
  disk_ok 30          # the tests write about 20 GB
  if [ "$DRY" = 1 ]; then
    for t in "${TILES[@]}"; do log "DRY: SMOOTH='${SM[$t]} ${SM[$t]} $((SM[$t] / 2))' DAMP=200 MAXJ=${MAXJ[$t]} b2_res_pipeline_v044.sh ${REG[$t]} 'prep queue run analyse'"; done
    return 0
  fi
  local pids=() r w
  for t in "${TILES[@]}"; do
    r=${REG[$t]}; w=${SM[$t]}
    ( cd $WT && B2_SUMMARY_OUT=$OUT/summaries/s5_restests SMOOTH="$w $w $((w / 2))" DAMP=200 MAXJ=${MAXJ[$t]} bash $W/b2_res_pipeline_v044.sh $r "prep queue run analyse" \
        >> $NEW/$r/pipeline.log 2>&1 ) & pids+=($!)
    log "resolution tests $r launched (SMOOTH $w, DAMP 200, MAXJ ${MAXJ[$t]}); log $NEW/$r/pipeline.log"
    sleep 5
  done
  waitall "resolution tests" "${pids[@]}"
  for t in "${TILES[@]}"; do
    r=${REG[$t]}; w=${SM[$t]}
    grep -qx "analyse_d200_s$w" $NEW/$r/pipeline.state || die "$r: analyse_d200_s$w not in pipeline.state"
    [ "$(grep -c ' done rc=0' $NEW/$r/res_tests/queue_d200_s$w/runner.log)" -ge 20 ] || die "$r: fewer than 20 runs with rc=0"
  done
  mkdir -p $OUT/checks
  local lg; lg=$(J masks)
  ( cd $WT && $PY - "$WT/data/tomo_v1/b2_res_tests" "$OUT/checks" <<'EOF'
import sys
from pathlib import Path
import numpy as np, pandas as pd
res, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for new, old in (("mendocino_gorda_c_m0g", "mendocino_gorda_c_m0"), ("blanco_m0g", "blanco_m0"), ("oregon_m0f", "oregon_m0"),
                 ("washington_m0g", "washington_m0")):
    a, b = np.load(res / new / "d200" / "resolution_mask.npz"), np.load(res / old / "d200" / "resolution_mask.npz")
    for k in [k for k in b.files if k.startswith("finest")]:
        x, y = a[k], b[k]
        if x.shape != y.shape:
            rows.append(dict(tile=new, var=k, note=f"shape {x.shape} vs {y.shape}")); continue
        for iz in range(x.shape[-1]) if x.ndim == 3 else [None]:
            xs, ys = (x[..., iz], y[..., iz]) if iz is not None else (x, y)
            d = ~((xs == ys) | (np.isnan(xs.astype(float)) & np.isnan(ys.astype(float))))
            rows.append(dict(tile=new, var=k, depth_index=iz, nodes=int(xs.size), changed=int(d.sum()),
                             resolved_new=int(np.isfinite(xs.astype(float)).sum()), resolved_old=int(np.isfinite(ys.astype(float)).sum())))
t = pd.DataFrame(rows); t.to_csv(out / "masks_new_vs_v031.csv", index=False); print(t.groupby(["tile", "var"])[["changed", "resolved_new", "resolved_old"]].sum())
EOF
  ) >> $lg 2>&1 || log "WARNING: mask comparison script failed (see $lg); masks themselves are complete"
  ( cd $WT && $MPY $W/b2_merge.py --product product_v044 --dry-run $OUT/checks/merged_v044_newmasks.nc --runs \
    "mendocino_gorda_c_m0g:d200_s480:mendocino_gorda_c_m0g:200,blanco_m0g:d200_s20:blanco_m0g:200,oregon_m0f:d200_s480:oregon_m0f:200,washington_m0g:d200_s480:washington_m0g:200" ) \
    >> $lg 2>&1 || die "dry-run merge with the new masks (log $lg)"
  st "resolution tests done; new masks (untracked, for PI review) in $WT/data/tomo_v1/b2_res_tests/<tile>/d200; comparison $OUT/checks/masks_new_vs_v031.csv; dry-run merge with them $OUT/checks/merged_v044_newmasks.nc (never staged; a model with the new masks needs a new label, PI)"
}

s6_v051() {
  [ "$WM" = "$WM051" ] || die "s6_v051 builds v0.5.1 with model/start-v051 ($WM051); V63_MODEL=$V63_MODEL selects $WM"
  git_ok $WM workflow scale; disk_ok 5
  fresh s6_v051 $S051
  [ -e $STG/cascadia_obs_tomo/v0.4.4.nc ] || die "no staged v0.4.4 ($STG)"
  echo "$PLATE050_SHA  $PLATE050" | sha256sum -c --quiet || die "plate_v0.5.0.nc sha256"
  local P=$S051/models/cascadia_obs_tomo
  if [ "$DRY" = 1 ]; then
    log "DRY: (cd $WMW) b4_v62_model.py build 0.5.1 --variant S050 --plate $S051/inputs/plate_v0.5.0.nc --store $S051/models --base-version 0.4.4 --base-store $STG --nll; b5_start_model.py qc/nodes/nodes --strip-sediment; base-swap check vs $V050"
    return 0
  fi
  mkdir -p $S051/inputs $S051/models
  [ -e $S051/inputs/plate_v0.5.0.nc ] || cp -p $PLATE050 $S051/inputs/
  local lg; lg=$(J build)
  if [ ! -e $P/v0.5.1_nll/reference.json ]; then
    aside $S051/models/cascadia_obs_tomo
    ( cd $WMW && $PY b4_v62_model.py build 0.5.1 --variant S050 --plate $S051/inputs/plate_v0.5.0.nc --store $S051/models \
        --base-version 0.4.4 --base-store $STG --nll ) >> $lg 2>&1 ||
      die "v0.5.1 build (a stop at the plate-top inversion check is a science result to report, not a driver bug; else NLL fields; log $lg)"
  fi
  [ -e $S051/qc/qc_v050.json ] || ( cd $WMW && $PY b5_start_model.py qc --product $P/v0.5.1.nc --out $S051/qc ) >> $lg 2>&1 || die "qc"
  ( cd $WMW && $PY b5_start_model.py nodes --product $P/v0.5.1.nc --out $S051/tomodd_nodes &&
    $PY b5_start_model.py nodes --strip-sediment --product $P/v0.5.1.nc --out $S051/tomodd_nodes ) >> $lg 2>&1 || die "tomoDD nodes"
  # base-swap check: v0.5.1 = the v0.5.0 rule with only the base model swapped (tests the blend rule, not equality)
  ( cd $WMW && $PY - "$V050" "$P/v0.5.1.nc" "$S051/base_swap_check.json" "$STG/cascadia_obs_tomo/v0.4.4.nc" 0.4.4 <<'EOF'
import hashlib, json, sys
import numpy as np, xarray as xr
# v0.5.1 must be the v0.5.0 recipe with only the base swapped (v0.4.2 -> v0.4.4). The builder's rule at rock nodes is
# v = (1 - w) v_base + w v_plate (oceanic_rule.blend, no top guard in S050), then the weighted D-B073 Vs cap offshore
# above shallow_crust_thickness_km. So: weights, medium, Moho and rule parameters identical; for Vp everywhere and Vs
# outside the cap area dv = (1 - w) (base_new - base_old) exactly (float32 rounding); in the cap area
# |dVs| <= max((1 - wS) |dVs_base|, (1 - wP) |dVp_base| / vpvs_cap); non-rock nodes keep the base's values.
v050, v051, out_json, base_expect, bv_expect = sys.argv[1:6]
TOL = 2e-5                                                   # km/s; float32 storage of v, w and the base (~1e-6)
a, b = xr.open_dataset(v050), xr.open_dataset(v051)
bad, out = [], {}
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()  # noqa: E731
for nm, ds in (("v0.5.0", a), ("v0.5.1", b)):
    if sha(ds.attrs["base_netcdf"]) != ds.attrs["base_netcdf_sha256"]:
        bad.append(f"{nm}: base file {ds.attrs['base_netcdf']} no longer matches the sha256 recorded at build")
out["base_version"], out["base_netcdf"] = b.attrs.get("base_version"), b.attrs.get("base_netcdf")
if out["base_version"] != bv_expect or out["base_netcdf"] != base_expect:
    bad.append(f"base {out['base_version']} {out['base_netcdf']}, expected {bv_expect} {base_expect}")
b0, b1 = xr.open_dataset(a.attrs["base_netcdf"]), xr.open_dataset(b.attrs["base_netcdf"])
rock = a.medium.values == 0
for v in ("medium", "offshore", "surface_elevation", "resolution_p", "resolution_s", "moho_depth", "plate_top",
          "ocean_domain"):
    if not np.array_equal(a[v].values, b[v].values, equal_nan=True):
        bad.append(f"{v} differs from v0.5.0")
r0, r1 = json.loads(a.attrs["oceanic_rule"]), json.loads(b.attrs["oceanic_rule"])
out["plate_sha256_identical"] = r0.get("plate_sha256") == r1.get("plate_sha256")
for k in ("plate_file", "plate_sha256"):
    r0.pop(k, None); r1.pop(k, None)
if r0 != r1:
    bad.append("oceanic rule parameters differ from v0.5.0")
for k in ("shallow_crust_vpvs", "shallow_crust_thickness_km"):
    if str(a.attrs.get(k)) != str(b.attrs.get(k)):
        bad.append(f"attribute {k} differs from v0.5.0")
sc, th = float(b.attrs["shallow_crust_vpvs"]), float(b.attrs["shallow_crust_thickness_km"])
dep = b.depth.values[:, None, None]
area = rock & (b.offshore.values[None] == 1) & (dep >= 0) & (dep + b.surface_elevation.values[None] <= th)
f8 = lambda ds, v: ds[v].values.astype("f8")  # noqa: E731
dbase = {}
for v in ("Vp", "Vs"):
    t = f"{v}_tomography"
    for nm, ds, bs in (("v0.5.0", a, b0), ("v0.5.1", b, b1)):
        if not np.array_equal(ds[t].values, bs[t].values, equal_nan=True):
            bad.append(f"{nm}: {t} is not its base's")
        if not np.array_equal(ds[v].values[~rock], bs[v].values[~rock], equal_nan=True):
            bad.append(f"{nm}: {v} at water/air nodes is not its base's")
    dbase[v] = f8(b, t) - f8(a, t)
w = {}
for v, wn in (("Vp", "oceanic_weight_p"), ("Vs", "oceanic_weight_s")):
    w0, w1 = f8(a, wn), f8(b, wn)
    w[v] = w1
    d = f8(b, v) - f8(a, v)
    res = np.abs(d - (1.0 - w1) * dbase[v])
    exact = rock & ~area if v == "Vs" else rock
    one = rock & (w0 == 1) & (w1 == 1)
    o = dict(weights_differing=int((np.abs(w0 - w1) > 1e-6).sum()),
             nodes_w_eq1=int(one.sum()), nodes_w_0999_to_1=int((rock & (w1 >= 0.999) & (w1 < 1)).sum()),
             max_abs_dv_where_w_eq1=float(np.nanmax(np.abs(d[one]))) if one.any() else 0.0,
             max_abs_residual_rule=float(np.nanmax(res[exact])), nodes_residual_gt_tol=int((res[exact] > TOL).sum()),
             nodes_changed_gt_1e4=int((np.abs(d[rock]) > 1e-4).sum()),
             median_abs_dv_where_w_lt1=float(np.nanmedian(np.abs(d[rock & (w1 < 1)]))),
             max_abs_dbase_rock=float(np.nanmax(np.abs(dbase[v][rock]))),
             nan_new=int(np.isnan(b[v].values[rock]).sum()),
             counts_new=dict(gt0=int((w1[rock] > 0).sum()), ge0999=int((w1[rock] >= 0.999).sum())),
             counts_v050=dict(gt0=int((w0[rock] > 0).sum()), ge0999=int((w0[rock] >= 0.999).sum())))
    if o["weights_differing"]:
        bad.append(f"{v}: {o['weights_differing']} oceanic weights differ from v0.5.0 (plate and masks are v0.5.0's)")
    if o["max_abs_dv_where_w_eq1"] > TOL:
        bad.append(f"{v} changed by {o['max_abs_dv_where_w_eq1']:.2e} km/s where the oceanic weight is 1")
    if o["nodes_residual_gt_tol"]:
        bad.append(f"{v}: {o['nodes_residual_gt_tol']} nodes off the rule dv = (1 - w) dbase (max {o['max_abs_residual_rule']:.2e})")
    if o["nan_new"]:
        bad.append(f"{v}: {o['nan_new']} NaN at rock nodes")
    out[v] = o
dvs = np.abs(f8(b, "Vs") - f8(a, "Vs"))
bound = np.maximum((1.0 - w["Vs"]) * np.abs(dbase["Vs"]), (1.0 - w["Vp"]) * np.abs(dbase["Vp"]) / sc)
exc = (dvs - bound)[area]
out["Vs_cap_area"] = dict(nodes=int(area.sum()), max_excess_over_bound=float(np.nanmax(exc)) if area.any() else 0.0,
                          cap_nodes_v050=int(a.shallow_crust_node.values.sum()), cap_nodes_new=int(b.shallow_crust_node.values.sum()))
if area.any() and out["Vs_cap_area"]["max_excess_over_bound"] > TOL:
    bad.append(f"Vs in the shallow-crust cap area changed more than the base allows (excess {out['Vs_cap_area']['max_excess_over_bound']:.2e})")
out["rock_nodes"] = [int(rock.sum()), int((b.medium.values == 0).sum())]
out["summary_head"] = b.attrs.get("summary", "")[:160]
out["vpvs_rock_range"] = [float(np.nanmin((b.Vp / b.Vs).values[rock])), float(np.nanmax((b.Vp / b.Vs).values[rock]))]
out["problems"] = bad
open(out_json, "w").write(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
sys.exit(1 if bad else 0)
EOF
  ) >> $lg 2>&1 || die "base-swap check ($S051/base_swap_check.json)"
  log "build counts: $(grep -h '"w_p_gt0"' $lg | tail -1 | cut -c1-300) (v0.5.0: rock_nodes 203988, w_p_gt0 60409, w_p_eq1 40694, w_s_gt0 60503)"
  ( cd $P && sha256sum v0.5.1.nc v0.5.1_plate.nc v0.5.1_nll/model.P.mod.buf v0.5.1_nll/model.S.mod.buf ) > $S051/SHA256SUMS
  st "v0.5.1 built (not registered): $P/v0.5.1.nc; base-swap check $S051/base_swap_check.json; qc $S051/qc"
}

v6_chain() {   # v6_chain STOP: the v6.1 recipe in v$V63_MODEL (b4_v6_relocate.sh, resumable through its state file)
  # never past STOP: a relaunch after STOP was recorded returns at once (the script also stops there itself), and
  # publish (commit, push, DONE marker, hand-off note) is refused by V6_NO_PUBLISH=1 and checked after the call
  if grep -qx "$1" $R63/b4_v6_relocate.state 2>/dev/null; then log "v6 chain already past $1 (state file)"; return 0; fi
  ( cd $WM && env VERSION=$V63_MODEL CATVER=6.3 V6_ROOT=$R63 V6_SCHEDULE=9999,16 MODEL_STORE=$V63_STORE MENV=$V63_MENV V6_LSS_SCALE=1 V6_NO_PUBLISH=1 \
      MAGDATA=$STG63/magnitudes V6_EVENT_FLAGS=$FLAGS61 PUBLISH_BRANCH=reloc/v63-never-published STOP_AFTER=$1 NPROC_GRID=48 \
      nice -n 10 bash workflow/10_tomography/b4_v6_relocate.sh 7>&- 9>&- >> $R63/b4_v6_relocate.log 2>&1 < /dev/null ) || return 1
  ! grep -qx publish $R63/b4_v6_relocate.state 2>/dev/null || die "the v6 chain recorded publish: trace (it must never run here)"
  [ "$(tail -1 $R63/b4_v6_relocate.state)" = "$1" ] || { log "v6 chain stopped at '$(tail -1 $R63/b4_v6_relocate.state 2>/dev/null)', expected $1"; return 1; }
}

s7_nll_grids() {
  git_ok $WM workflow scale
  fresh s7_nll_grids $(dirname $R63)
  case $V63_MODEL in
    0.4.4) [ -e $STG/cascadia_obs_tomo/v0.4.4.nc ] && [ -e $STG/cascadia_obs_tomo/v0.4.4.provenance.json ] ||
             die "no staged v0.4.4 + provenance ($STG)" ;;
    0.5.1) [ -e $MK/s6_v051.DONE ] || die "s6_v051 is not DONE: no v0.5.1"
           [ -e $V63_STORE/cascadia_obs_tomo/v0.5.1.nc ] && [ -e $V63_STORE/cascadia_obs_tomo/v0.5.1_nll/reference.json ] ||
             die "no v0.5.1 product + NLL reference field ($V63_STORE/cascadia_obs_tomo)"
           ( cd $V63_STORE/cascadia_obs_tomo && sha256sum -c --quiet $S051/SHA256SUMS ) ||
             die "v0.5.1 files differ from $S051/SHA256SUMS (written at s6)" ;;
    0.5.2) [ -e $V052_BUILD_DONE ] || die "no v0.5.2 build marker $V052_BUILD_DONE"
           [ -e $V63_STORE/cascadia_obs_tomo/v0.5.2.nc ] && [ -e $V63_STORE/cascadia_obs_tomo/v0.5.2_nll/reference.json ] ||
             die "no v0.5.2 product + NLL reference field ($V63_STORE/cascadia_obs_tomo)"
           # SHA256SUMS of v0.5.2 lists inputs/ and tomodd_nodes/ relative to $S052, the rest to models/cascadia_obs_tomo
           ( cd $S052 && awk '$2 ~ /^(inputs|tomodd_nodes)\//' SHA256SUMS | sha256sum -c --quiet ) &&
           ( cd $V63_STORE/cascadia_obs_tomo && awk '$2 !~ /^(inputs|tomodd_nodes)\//' $S052/SHA256SUMS | sha256sum -c --quiet ) ||
             die "v0.5.2 files differ from $S052/SHA256SUMS (written at the build)"
           # D-B165: the physical-range check of this very product must be PASS before its grids are built
           $ENV/bin/python - "$V052_RANGE" "$V63_STORE/cascadia_obs_tomo/v0.5.2.nc" <<'EOF' || die "v0.5.2 range check record $V052_RANGE is not PASS for this product"
import hashlib, json, os, sys
r = json.load(open(sys.argv[1])); nc = sys.argv[2]
h = hashlib.sha256(open(nc, "rb").read()).hexdigest()
ok = r.get("verdict") == "PASS" and not r.get("stops") and os.path.realpath(r.get("product", "")) == os.path.realpath(nc) \
    and r.get("product_sha256") == h
print(f"range check {r.get('verdict')} stops {r.get('stops')} product sha256 {'matches' if r.get('product_sha256') == h else 'DIFFERS'}")
sys.exit(0 if ok else 1)
EOF
           ;;
  esac
  g1_ok v$V63_MODEL $V63_STORE/cascadia_obs_tomo/v$V63_MODEL.nc
  log "v6.3 in $V63_DESC: VERSION=$V63_MODEL MODEL_STORE=$V63_STORE MENV=$V63_MENV V6_ROOT=$R63 TIME=$V63_TIME"
  local free; free=$(df -BG --output=avail $(dirname $(dirname $R63)) | tail -1 | tr -dc 0-9)
  [ "$free" -gt 900 ] || die "$(dirname $(dirname $R63)) has $free GB free; the v6.3 run needs about 640 GB"
  if [ "$DRY" = 1 ]; then
    log "DRY: control files (nproc 'auto 48 84', nproc_lss 'auto 16 32', nproc_heldout 4, nproc_grid 'auto 32 84'); (cd $WM) VERSION=$V63_MODEL CATVER=6.3 V6_ROOT=$R63 MODEL_STORE=$V63_STORE MENV=$V63_MENV V6_LSS_SCALE=1 V6_NO_PUBLISH=1 STOP_AFTER=gridcheck b4_v6_relocate.sh"
    return 0
  fi
  mkdir -p $R63/control
  [ -e $R63/control/nproc ] || { echo "auto 48 84" > $R63/control/nproc; echo "auto 16 32" > $R63/control/nproc_lss
                                 echo 4 > $R63/control/nproc_heldout; echo "auto 32 84" > $R63/control/nproc_grid; }
  [ -e $(dirname $R63)/README.md ] || printf '%s\n' "# $(dirname $R63): scratch of catalog v6.3 (D-B162), PI Marine Denolle's project" \
    "Reproducible intermediates (NonLinLoc grids, SSST grids, NLLoc work folders). Products go to $STG63." \
    "/wd1 must keep 500 GB free (PI rule; D-B126 precedent). Code: branch $(git -C $WM branch --show-current) ($WM). Driver: $R1/run_chain.sh." \
    > $(dirname $R63)/README.md
  v6_chain gridcheck || die "v6 chain grids part (log $R63/b4_v6_relocate.log)"
  log "grids: $(grep -h 'grids:' $R63/b4_v6_relocate.log | tail -1 | cut -c1-400)"
  log "wide: $(grep -h 'wide:' $R63/b4_v6_relocate.log | tail -1 | cut -c1-200)"
  st "NonLinLoc grids of v$V63_MODEL done ($R63/$V63_TIME, wide_$V63_TIME, grids_$V63_TIME.md5, check json); next: G1 on the grid field (g1_runner.py <model nc> --field $R63/work_$V63_TIME --label v${V63_MODEL}_grids) before s8"
}

s8_reloc_v63() {
  git_ok $WM workflow scale; disk_ok 5
  fresh s8_reloc_v63 $STG63
  grep -qx gridcheck $R63/b4_v6_relocate.state 2>/dev/null || die "grids not checked (s7_nll_grids)"
  g1_ok v${V63_MODEL}_grids $V63_STORE/cascadia_obs_tomo/v$V63_MODEL.nc $R63/work_$V63_TIME
  if [ "$DRY" = 1 ]; then
    log "DRY: (cd $WM) same env STOP_AFTER=acceptance b4_v6_relocate.sh (obs .. acceptance); copy catalog to $STG63; b4_v62_acceptance.py vs v6.1"
    return 0
  fi
  mkdir -p $STG63
  v6_chain acceptance || die "v6 chain relocation part (log $R63/b4_v6_relocate.log)"
  local f
  for f in catalog_b4_v6.3.csv catalog_b4_v6.3.manifest.json catalog_b4_v6.3_hypo.csv catalog_b4_v6.3_hypo.manifest.json acceptance_v6.3.html; do
    [ -e $STG63/$f ] && cmp -s $R63/catalog/$f $STG63/$f && continue
    [ -e $STG63/$f ] && die "$STG63/$f exists and differs: refusing to overwrite"
    cp -p $R63/catalog/$f $STG63/
  done
  cp -pn $R63/v63/terms/station_terms.in $STG63/station_terms_v6.3.in
  cp -pn $R63/grids_$V63_TIME.md5 $R63/grids_$V63_TIME.check.json $R63/$V63_TIME/b4_time_grids_$V63_TIME.manifest.json $STG63/
  cp -pn $R63/heldout/heldout.csv $R63/heldout/scores.json $STG63/ 2>/dev/null || true
  mkdir -p $STG63/chain_acceptance && cp -pn $WM/data/tomo_v1/b4/v6.3/* $WM/data/tomo_v1/depth_literature/paired_v6.3.* $STG63/chain_acceptance/ 2>/dev/null || true
  local lg; lg=$(J acceptance_vs_v61)
  [ -s $STG63/acceptance_v6.3_vs_v6.1.html ] || ( cd $WMW && $PY b4_v62_acceptance.py --catalog $STG63/catalog_b4_v6.3.csv \
      --out $STG63/acceptance_v6.3_vs_v6.1.html --label v6.3 --mags $STG63/magnitudes/cascadia_catalog_v6.3_magnitudes_converged.csv \
      --tables $STG63/acceptance_v6.3_vs_v6.1_tables --ssst $R63/v63 --grid-manifest $R63/$V63_TIME/b4_time_grids_$V63_TIME.manifest.json \
      --note "Catalog v6.3 (D-B162): the v6.1 recipe (NLL-SSST 9999-16 km + coherence, picks v4.1tc, v6.1 event flags) in $V63_DESC. Two differences from v6.1, not one: the model, and the SSST corrections path-scaled (D-B128; the literal v6.1 code writes SSST grids with negative travel times). A v6.1 vs v6.3 difference is not a model-only effect. Not registered, not uploaded." ) \
      >> $lg 2>&1 || die "b4_v62_acceptance.py (log $lg)"
  ( $PY - "$STG63/catalog_b4_v6.3.csv" "$R63/obs_tiles_v6/obs_meta.json" "$V61CAT" <<'EOF'
import json, sys
import pandas as pd
c = pd.read_csv(sys.argv[1], low_memory=False); o = json.load(open(sys.argv[2])); r = pd.read_csv(sys.argv[3], low_memory=False)
loc = c.loc_source.astype(str).eq("nll3d")
rec = dict(rows=len(c), located=int(loc.sum()), above_surface=int(c.above_surface.fillna(False).astype(bool).sum()),
           nan_depth_located=int(c.depth[loc].isna().sum()), obs=o["counts"], v61_rows=len(r),
           v61_located=int(r.loc_source.astype(str).eq("nll3d").sum()), floor_limited=int(c.floor_limited.fillna(False).astype(bool).sum()),
           deep_pass=int(c.deep_pass.fillna(False).astype(bool).sum()), edge_pass=int(c.edge_pass.fillna(False).astype(bool).sum()))
print(json.dumps(rec, indent=1))
bad = [k for k in ("above_surface", "nan_depth_located") if rec[k]] + (["events_in_catalog != 172342"] if o["counts"].get("events_in_catalog") != 172342 else [])
json.dump(dict(rec, problems=bad), open(sys.argv[1].replace(".csv", "_gate.json"), "w"), indent=1)
sys.exit(1 if bad else 0)
EOF
  ) >> $lg 2>&1 || die "catalog gate ($STG63/catalog_b4_v6.3_gate.json)"
  ( cd $STG63 && find . -maxdepth 1 -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum ) > $STG63/SHA256SUMS
  st "catalog v6.3 staged: $STG63/catalog_b4_v6.3.csv md5 $(md5sum < $STG63/catalog_b4_v6.3.csv | cut -c1-32); acceptance vs v6.1 $STG63/acceptance_v6.3_vs_v6.1.html; gate $STG63/catalog_b4_v6.3_gate.json"
}

s9_acceptance() {
  fresh s9_acceptance $ACC
  [ -s $STG63/catalog_b4_v6.3.csv ] || die "no catalog v6.3 ($STG63)"
  [ -s $ACC_SCRIPTS/score_v63.py ] || die "no scoring script $ACC_SCRIPTS/score_v63.py"
  if [ "$DRY" = 1 ]; then log "DRY: $ACC_SCRIPTS/*.py -> $ACC/scripts; score_v63.py --catalog $STG63/catalog_b4_v6.3.csv --out $ACC"; return 0; fi
  mkdir -p $ACC/scripts && cp -p $ACC_SCRIPTS/*.py $ACC/scripts/
  ( cd $ACC && $PY $ACC/scripts/score_v63.py --catalog $STG63/catalog_b4_v6.3.csv --label v6.3 --out $ACC ) > $(J score) 2>&1 ||
    die "scoring (log $LG/$CUR/score.log)"
  st "acceptance of v6.3 written (private, contains v4B): $ACC/acceptance_v6.3.md"
}

# ------------------------------------------------------------------ main
mkdir -p $MK $LG
if [ "$DRY" != 1 ]; then
  exec 7> $R1/run_chain.lock
  if ! flock -n 7; then
    exec 7>&-        # close our own descriptor first, so the list below names only the holders
    holders=$(find /proc/[0-9]*/fd -lname "$R1/run_chain.lock" 2>/dev/null | cut -d/ -f3 | sort -u | tr '\n' ' ' || true)
    echo "- $(now): [D-B162 chain] relaunch refused: $R1/run_chain.lock is held (pids $holders: an old driver or its child jobs still run; never delete the lock)" >> $ST
    die "another run_chain.sh or its child jobs hold $R1/run_chain.lock (pids $holders); check with pgrep -g <pgid>; never delete the lock"
  fi
fi
on_signal() {   # killed: mark the running step FAILED (its children may still run: same process group)
  trap - TERM INT
  local g; g=$(ps -o pgid= $$ | tr -d ' ')
  if [ -n "${CUR:-}" ] && [ -e $MK/$CUR.RUNNING ]; then
    rm -f $MK/$CUR.RUNNING
    echo "$(now) driver pid $$ killed by SIG$1; children may still run (pgrep -g $g)" > $MK/$CUR.FAILED
    st "step $CUR FAILED: driver pid $$ killed by SIG$1. Child jobs may still run: pgrep -g $g, stop them with kill -TERM -$g before a relaunch"
  fi
  log "killed by SIG$1"
  exit 143
}
trap 'on_signal TERM' TERM
trap 'on_signal INT' INT
first=-1
for i in "${!STEPS[@]}"; do [ -e $MK/${STEPS[$i]}.DONE ] || { first=$i; break; }; done
[ $first = -1 ] && { log "every step is DONE"; exit 0; }
start=$(idx "${RESUME:-${STEPS[$first]}}"); stop=$(idx "$STOP_AFTER")
[ "$start" -ge 0 ] && [ "$stop" -ge 0 ] || die "unknown RESUME_FROM '$RESUME' or STOP_AFTER '$STOP_AFTER' (steps: ${STEPS[*]})"
for ((i = 0; i < start; i++)); do [ -e $MK/${STEPS[$i]}.DONE ] || die "RESUME_FROM=${STEPS[$start]}: earlier step ${STEPS[$i]} is not DONE"; done
pin_code
DRV_MD5=$(md5sum < "$0" | cut -c1-8)
log "start (pid $$, pgid $(ps -o pgid= $$ | tr -d ' '), steps ${STEPS[$start]} .. $STOP_AFTER, dry $DRY; driver $SRC_DRIVER md5 $DRV_MD5 run from $0; tomo code $(git -C $WT rev-parse --short=8 HEAD), model/reloc code $(git -C $WM rev-parse --short=8 HEAD))"
[ "$DRY" = 1 ] || echo "- $(now): [D-B162 chain] LAUNCHED run_chain.sh pid $$ pgid $(ps -o pgid= $$ | tr -d ' ') (steps ${STEPS[$start]} .. $STOP_AFTER; driver md5 $DRV_MD5); driver log $LG/driver.log (stdout of the launch); markers $MK; step logs $LG" >> $ST
for ((i = start; i <= stop; i++)); do
  CUR=${STEPS[$i]}
  if [ -e $MK/$CUR.DONE ]; then log "already DONE ($(cat $MK/$CUR.DONE)): skipped"; continue; fi
  if [ -e $R1/HOLD ] || [ -e $R1/HOLD_$CUR ]; then
    log "HOLD file present ($R1/HOLD or HOLD_$CUR): stopping cleanly before $CUR"
    [ "$DRY" = 1 ] || st "chain held before $CUR (HOLD file); remove it and relaunch with RESUME_FROM=$CUR"
    CUR=""; exit 0
  fi
  if [ "$DRY" = 1 ]; then
    set +e; ( set -eE; trap 'log "ERROR: exit $? at line $LINENO: $BASH_COMMAND"' ERR; $CUR ) 2>&1 | sed "s/^/[dry] /"; rc=${PIPESTATUS[0]}; set -e
    log "dry check $CUR: $([ $rc = 0 ] && echo ok || echo "FAILED (expected while an earlier step has not run)")"
    continue
  fi
  rm -f $MK/$CUR.FAILED; echo "$$ $(ps -o pgid= $$ | tr -d ' ') $(now)" > $MK/$CUR.RUNNING
  st "step $CUR started (pid $$; code tomo/mins1-rebuild $(git -C $WT rev-parse --short=8 HEAD), $(git -C $WM branch --show-current) $(git -C $WM rev-parse --short=8 HEAD); V63_MODEL=$V63_MODEL; log $LG/$CUR.log; markers $MK/$CUR.*)"
  log "step started"
  t0=$(date +%s)
  set +e; ( set -eE; trap 'log "ERROR: exit $? at line $LINENO: $BASH_COMMAND"' ERR; $CUR ) >> $LG/$CUR.log 2>&1 & spid=$!
  wait $spid; rc=$?; set -e
  dt=$(( ($(date +%s) - t0) / 60 ))
  rm -f $MK/$CUR.RUNNING
  if [ $rc = 0 ]; then
    echo "$(now) ($dt min)" > $MK/$CUR.DONE
    log "step DONE ($dt min)"; st "step $CUR DONE ($dt min); next ${STEPS[$((i + 1))]:-none}"
  else
    echo "$(now) exit $rc after $dt min; log $LG/$CUR.log" > $MK/$CUR.FAILED
    log "step FAILED (exit $rc, $dt min): $(grep -h 'ERROR\|FAILED' $LG/$CUR.log | tail -2 | tr '\n' ' ')"
    st "step $CUR FAILED (exit $rc after $dt min): $(grep -h 'ERROR' $LG/$CUR.log | tail -1 | cut -c1-300); log $LG/$CUR.log. Fix the cause, then relaunch the same command with RESUME_FROM=$CUR (finished jobs are kept; to redo a job rename its folder to <folder>_failed_<date>, never delete)"
    CUR=""
    exit 1
  fi
done
CUR=""
log "stopped after $STOP_AFTER"
[ "$DRY" = 1 ] || st "chain stopped cleanly after $STOP_AFTER"
