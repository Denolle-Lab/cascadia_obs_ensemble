#!/usr/bin/env bash
# Sourced by evals/run_shipped.sh and evals_local/run_local.sh.
#
# `claude plugin eval` walks the target plugin directory to hide its eval directories from the agent
# and refuses a directory with more than 20000 entries ("a plugin directory holds more than 20000
# entries to check for eval directories"). The plugin's pixi environment (.pixi/) alone holds about
# 21000, so the suites evaluate a copy of the plugin without .pixi/, with .pixi linked back to the
# real environment: `seismo` then runs without a reinstall, and the walk does not follow the link
# (checked with claude 2.1.337: a copy with the link evaluates, the real directory does not).
#
# plugin_copy <plugin dir>  -> prints the path of the refreshed copy
# The copy lives in $EVAL_WORK (default ~/.cache/seismo-agents-eval/seismo-agents). The path is
# stable, so the trust prompt of `claude plugin eval` is answered once (or pass TRUST=1).
plugin_copy() {
  local src="$1"
  local work="${EVAL_WORK:-${XDG_CACHE_HOME:-$HOME/.cache}/seismo-agents-eval}"
  local dst="$work/seismo-agents"
  command -v rsync >/dev/null 2>&1 || { echo "error: rsync not found (needed to copy the plugin without .pixi/)" >&2; return 1; }
  mkdir -p "$dst"
  rsync -a --delete --exclude /.pixi --exclude /evals/results --exclude /evals_local/results \
    --exclude __pycache__ --exclude /.pytest_cache "$src/" "$dst/" >&2 || return 1
  if [[ -d "$src/.pixi" ]]; then
    ln -sfn "$src/.pixi" "$dst/.pixi"
  fi
  local n
  n="$(find "$dst" | wc -l)"
  if (( n > 20000 )); then
    echo "error: the plugin copy still holds $n entries (limit 20000); look for large directories in $src" >&2
    return 1
  fi
  echo "$dst"
}
