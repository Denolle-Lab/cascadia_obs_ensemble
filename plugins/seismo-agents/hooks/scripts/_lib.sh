#!/usr/bin/env bash
# Shared helpers for seismo-agents hooks. Hooks read the tool call as JSON on stdin.
# Exit 2 blocks the call and shows stderr to Claude; exit 0 allows it.
APPROVALS_DIR="${SEISMO_APPROVALS_DIR:-$HOME/.seismo-agents/approvals}"
read_input() { INPUT="$(cat)"; }
field() { # field <jq path>
  if command -v jq >/dev/null 2>&1; then printf '%s' "$INPUT" | jq -r "$1 // empty" 2>/dev/null
  else printf '%s' "$INPUT" | python3 -c "import json,sys;d=json.load(sys.stdin);k='$1'.lstrip('.').split('.');
v=d
for p in k:
  v=v.get(p,{}) if isinstance(v,dict) else {}
print(v if isinstance(v,str) else '')" 2>/dev/null; fi
}
approved() { # approved <action>: a PI approval file younger than 24 h exists
  local f="$APPROVALS_DIR/$1"
  [[ -f "$f" ]] && [[ $(( $(date +%s) - $(stat -c %Y "$f" 2>/dev/null || stat -f %m "$f") )) -lt 86400 ]]
}
block() { echo "seismo-agents guard: $*" >&2; exit 2; }
