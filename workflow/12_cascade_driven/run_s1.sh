#!/usr/bin/env bash
# S1 (D-B123): run the registered catalog tests T1-T4 on one catalog (RULES_catalog_tests.md, section 13).
#
#   bash run_s1.sh CATALOG.csv [OUT_DIR] [extra s1_run.py options, e.g. --stage primary --workers 64]
#   (OUT_DIR defaults to s1/run_<catalog name>; e.g. bash run_s1.sh CATALOG.csv --families FAMILIES.csv.gz)
#   bash run_s1.sh --dry-run FAKE.csv OUT_DIR      (fake catalogs from s1_fake_catalog.py only)
#
# Not to be run on catalog v6.1 or v6.2 before the PI approves the rules (D-B140-D-B149) and v6.2 passes G0.
# Amendment A3: a v4B runner input (s1_v4b_input.py; header column catalog_version) is an exploratory run. Its output
# defaults to the private study folder (never inside git), the log starts with its label (A4: the label of the input's
# magnitude source, s1_common.V4B_LABEL or V4B_LABEL_V61M), and s1_run.py refuses a real
# v4B run without an adopted PI decision (--pi-decision D-Bnnn) and the committed runner input of s1_v4b/input/.
# s1_run.py --preflight-only runs first: a refused run writes no folder and no log.
# Checks, in order: the working tree of workflow/12_cascade_driven has no uncommitted change; the catalog md5 equals
# the entry in the MD5SUMS file next to the catalog (not needed for --dry-run); the synthetic study outputs exist.
# Then runs s1_run.py, which records the commit, the md5 of the rules and of s1_tests.py, and resumes from its cache.
#
# Code fix CF6 (RULES 17, s1_runctl.py). Start detached:
#   setsid nohup bash run_s1.sh ... > OUT.stdout 2>&1 < /dev/null &
# The process group (PGID) is printed in the log, in progress.json and in OUT/.s1_run.lock. Stop:
#   kill -TERM -- -<PGID>
# (the runner logs the stop, writes progress state "stopped", terminates its workers and exits 143; the workers also
# die if the main process is killed). Resume: the same command on the same OUT, from a clean clone at the same commit;
# a resume at other code or inputs, and a second runner on OUT, are refused before the log is touched.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIXI=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default
PY="$PIXI/bin/python"
DRY=0
if [[ "${1:-}" == "--dry-run" ]]; then DRY=1; shift; fi
CAT="${1:?usage: run_s1.sh [--dry-run] CATALOG.csv [OUT_DIR] [s1_run.py options]}"; shift
CAT="$(readlink -f "$CAT")"
TAG="$(basename "$CAT" .csv)"
OUT="/wd1/mdenolle_data/paper_plan/cascade_driven/s1/run_${TAG}"
LABEL=""
HDR="$(head -1 "$CAT" | tr -d '\r')"
if [[ ",$HDR," == *",catalog_version,"* ]]; then                        # A3: v4B runner input
  LABEL="$(cd "$HERE" && LD_LIBRARY_PATH="$PIXI/lib" "$PY" -c 'import sys, s1_common as C
print(C.V4B_LABEL_V61M if C.mag_source(sys.argv[1]) == C.MAG_V61M else C.V4B_LABEL)' "$CAT")"   # A3; A4 (R4)
  OUT="/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/s1_v4b/run_${TAG}"
fi
if [[ $# -gt 0 && "$1" != --* ]]; then OUT="$1"; shift; fi      # OUT_DIR is optional; options start with --
if [[ -n "$LABEL" ]]; then
  OUT_PARENT="$(dirname "$OUT")"
  while [[ ! -d "$OUT_PARENT" ]]; do OUT_PARENT="$(dirname "$OUT_PARENT")"; done
  if [[ "$(git -C "$OUT_PARENT" rev-parse --is-inside-work-tree 2>/dev/null)" == "true" ]]; then
    echo "refusing to run (A3): $OUT is inside a git work tree; v4B outputs stay private"; exit 1
  fi
fi
if [[ -n "$(git -C "$HERE" status --porcelain -- "$HERE")" ]]; then
  echo "refusing to run: uncommitted changes in $HERE"; git -C "$HERE" status --short -- "$HERE"; exit 1
fi
MD5="$(md5sum "$CAT" | cut -d' ' -f1)"
if [[ $DRY -eq 0 ]]; then
  REG="$(dirname "$CAT")/MD5SUMS"
  [[ -f "$REG" ]] || { echo "refusing to run: no MD5SUMS next to $CAT"; exit 1; }
  WANT="$(awk -v f="$(basename "$CAT")" '$2 == f || $2 == "*"f || $2 ~ "/"f"$" {print $1}' "$REG" | head -1)"
  [[ "$WANT" == "$MD5" ]] || { echo "refusing to run: md5 $MD5 is not the registered $WANT"; exit 1; }
  SYN=/wd1/mdenolle_data/paper_plan/cascade_driven/s1/synthetic
  [[ -f "$SYN/run_meta.json" ]] || { echo "refusing to run: synthetic study not finished ($SYN/run_meta.json)"; exit 1; }
  [[ -f "$SYN/amendments.json" && "$SYN/amendments.json" -nt "$SYN/run_meta.json" ]] \
    || { echo "refusing to run: run s1_power.py on the finished study first ($SYN/amendments.json)"; exit 1; }
  EXTRA=()
else
  case "$TAG" in fake*|*fake*) ;; *) echo "--dry-run is for fake catalogs (file name must contain 'fake')"; exit 1;; esac
  EXTRA=(--dry-run)
fi
# A3.7: the runner's own checks (fake marker for a dry run, v4B guards) run before anything is written
PRE="$(cd "$HERE" && LD_LIBRARY_PATH="$PIXI/lib" nice -n 10 "$PY" s1_run.py --catalog "$CAT" --md5 "$MD5" \
  --out "$OUT" --preflight-only ${EXTRA[@]+"${EXTRA[@]}"} "$@")" \
  || { [[ -z "${PRE:-}" ]] || echo "$PRE"; echo "refused by s1_run.py before any output"; exit 1; }
echo "$PRE"
# A5 (review F9): the study s1_run.study_for picks for this input (a v61M input: the combined study, also without
# --syn); the CF6 check compares that study with the first session's, so the same command resumes the run
STUDY="$(printf '%s\n' "$PRE" | sed -n 's/^study (A5): //p' | tail -1)"
[[ -n "$STUDY" ]] || { echo "refusing to run (A5): s1_run.py --preflight-only named no study"; exit 1; }
# CF6: no second runner on OUT, no resume at other code or inputs (s1_run.py checks again, under its lock)
(cd "$HERE" && LD_LIBRARY_PATH="$PIXI/lib" nice -n 10 "$PY" s1_runctl.py --check "$OUT" --md5 "$MD5" --label "$LABEL" \
  "$@" --syn "$STUDY") || { echo "${LABEL:+$LABEL: }refused by s1_runctl.py before any output"; exit 1; }
mkdir -p "$OUT"
[[ -z "$LABEL" ]] || echo "$LABEL" | tee -a "$OUT/run_s1.log"
echo "${LABEL:+$LABEL: }commit $(git -C "$HERE" rev-parse HEAD) catalog $CAT md5 $MD5 out $OUT" \
  "started $(date '+%Y-%m-%d %H:%M %Z')" | tee -a "$OUT/run_s1.log"
cd "$HERE"
# CF6: on kill -TERM -- -<PGID> this script waits for s1_run.py (trap), and tee ignores the signal, so the runner's
# stop lines reach the log; the exit status is the runner's (143 after a stop).
trap ':' TERM INT
LD_LIBRARY_PATH="$PIXI/lib" nice -n 10 "$PY" s1_run.py --catalog "$CAT" --md5 "$MD5" --out "$OUT" ${EXTRA[@]+"${EXTRA[@]}"} "$@" \
  2>&1 | (trap '' TERM INT; exec tee -a "$OUT/run_s1.log")
