#!/bin/bash
# Run one FMTOMO distribution example (tomo3d driver) in a copy of the example folder.
# FMTOMO itself is not in git (no licence; iLab conditions forbid passing it on): it is read from BIN.
# Usage: run_example.sh <bin dir> <example run dir> [ak135 dir]
set -euo pipefail
BIN=$1; RUN=$2; AK=${3:-}
cd "$RUN"
if [ -n "$AK" ]; then cp "$AK/ak135.hed" "$AK/ak135.tbl" .; fi
export PATH="$BIN:$PATH"
date -Iseconds > run.start
/usr/bin/time -v nice -n 15 zsh "$BIN/tomo3d" > tomo3d.stdout 2> tomo3d.time </dev/null
echo $? > run.rc
date -Iseconds > run.end
