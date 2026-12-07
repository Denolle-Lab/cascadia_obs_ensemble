#!/usr/bin/env bash
# Shared helpers for seismo-agents hooks. Hooks read the tool call as JSON on stdin.
# Exit 2 blocks the call and shows stderr to Claude; exit 0 allows it.
# Paths come from the plugin root (hooks.json calls the scripts through ${CLAUDE_PLUGIN_ROOT}; here the
# root is taken from this script's own location, so a copy of the plugin reads its own files) and the
# user's site config (lib/seismo_agents/site.sh: environment, then the site file). The approvals
# directory defaults to $HOME/.seismo-agents/approvals; the hooks fail closed (no approval file, no action).
# A malformed site file (status 2 of the reader) also fails closed: SITE_PROBLEM holds the reader's
# message (file and line), no approval is honoured and the guards name the problem in every block.
SEISMO_HOOK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../../lib/seismo_agents/site.sh
source "$SEISMO_HOOK_ROOT/lib/seismo_agents/site.sh"
SITE_FILE="$(seismo_site_file)"
SITE_PROBLEM="$(seismo_site_validate 2>&1 >/dev/null)" || {
  [[ -n "$SITE_PROBLEM" ]] || SITE_PROBLEM="seismo-agents: the site config $SITE_FILE could not be read"
}
APPROVALS_DIR=""
if [[ -z "$SITE_PROBLEM" ]]; then
  APPROVALS_DIR="$(seismo_site_get SEISMO_APPROVALS_DIR 2>/dev/null)"; st=$?
  if [[ $st == 2 ]]; then
    SITE_PROBLEM="$(seismo_site_get SEISMO_APPROVALS_DIR 2>&1 >/dev/null)"
    [[ -n "$SITE_PROBLEM" ]] || SITE_PROBLEM="seismo-agents: SEISMO_APPROVALS_DIR in $SITE_FILE could not be expanded"
    APPROVALS_DIR=""
  fi
fi
[[ -z "$APPROVALS_DIR" ]] && APPROVALS_DIR="$HOME/.seismo-agents/approvals"
case "$APPROVALS_DIR" in "~/"*) APPROVALS_DIR="$HOME/${APPROVALS_DIR#\~/}" ;; esac
APPROVALS_DIR="${APPROVALS_DIR%/}"
read_input() { INPUT="$(cat)"; }
field() { # field <jq path>
  if command -v jq >/dev/null 2>&1; then printf '%s' "$INPUT" | jq -r "$1 // empty" 2>/dev/null
  else printf '%s' "$INPUT" | python3 -c "import json,sys;d=json.load(sys.stdin);k='$1'.lstrip('.').split('.');
v=d
for p in k:
  v=v.get(p,{}) if isinstance(v,dict) else {}
print(v if isinstance(v,str) else '')" 2>/dev/null; fi
}
approved() { # approved <action>: a PI approval file younger than 24 h exists (never with a broken site file)
  [[ -z "$SITE_PROBLEM" ]] || return 1
  local f="$APPROVALS_DIR/$1"
  [[ -f "$f" ]] && [[ $(( $(date +%s) - $(stat -c %Y "$f" 2>/dev/null || stat -f %m "$f") )) -lt 86400 ]]
}
block() { echo "seismo-agents guard: $*" >&2; exit 2; }
# The fix for a guarded action while the site file is malformed: repair the file, not approve.
site_block() { # site_block <what needs approval>
  block "$1 needs the PI's approval, and approvals cannot be read while the site config is malformed. $SITE_PROBLEM. Fix that line (seismo site check shows every problem), then ask the PI to approve."
}
